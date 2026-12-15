"""Plan-and-Execute: planner → executor → replanner.

START → planner → executor → replanner → (execute → executor | finish → END)

planner складає весь план одразу, executor виконує ОДИН крок через ReAct-агента із захистами,
replanner після кожного кроку вирішує: continue / replan / finish.
"""
import operator
import re
from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, model_validator

from advisor import trajectory
from advisor.agents import fresh_guard_state
from advisor.config import get_logger

log = get_logger("plan_execute")

MAX_REPLANS = 3


# ---------------------------------------------------------------- структуровані виходи

class Plan(BaseModel):
    """План розв'язання фінансової задачі клієнта"""

    goal: str = Field(
        ...,
        description=(
            "Головна ціль задачі одним реченням: що саме клієнт хоче дізнатися "
            "чи порівняти, і за яких вхідних умов."
        ),
    )
    steps: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "Упорядкований список кроків плану. Правила для кожного кроку: "
            "(1) один крок — рівно одна дія: один виклик одного інструмента, "
            "або одне порівняння, або одне припущення; "
            "(2) у кроці вже вказані конкретні числа (сума, ставка, термін), "
            "а не загальні слова на кшталт «за відомою ставкою»; "
            "(3) якщо крок використовує результат попереднього, назви його за змістом "
            "(наприклад, «сума на депозиті з розрахунку вище»), а не за номером кроку; "
            "(4) якщо даних бракує, окремий крок починається зі слова ПРИПУЩЕННЯ; "
            "(5) не нумеруй кроки в тексті. "
            "Останній крок завжди — порівняння отриманих результатів і висновок, "
            "у якому перелічено всі припущення."
        ),
    )


class ReplanDecision(BaseModel):
    """Рішення реплановщика після виконання чергового кроку плану"""

    action: Literal["continue", "replan", "finish"] = Field(
        ...,
        description=(
            "Що робити далі. "
            "'continue' — останній крок виконано успішно, решта плану залишається актуальною, "
            "продовжуй із наступного кроку. "
            "'replan' — крок не вдався (помилка інструмента, неочікуваний результат) "
            "або результати показали, що решту плану треба змінити; тоді заповни updated_plan. "
            "'finish' — даних уже достатньо, щоб відповісти клієнтові, навіть якщо в плані "
            "лишилися кроки, або всі кроки виконано; тоді заповни final_answer."
        ),
    )
    updated_plan: Optional[list[str]] = Field(
        default=None,
        description=(
            "Тільки для action='replan': нові кроки, які ще треба виконати. "
            "Не повторюй уже виконані кроки. Кожен крок за тими самими правилами: "
            "одна дія, конкретні числа, посилання на результати попередніх кроків. "
            "Для інших action залишай None."
        ),
    )
    final_answer: Optional[str] = Field(
        default=None,
        description=(
            "Тільки для action='finish': повна підсумкова відповідь клієнтові українською. "
            "Усі числа бери з результатів виконаних кроків, прості дії над ними покажи "
            "формулою, перелічи всі припущення й чітко познач, які висновки від них залежать. "
            "Для інших action залишай None."
        ),
    )
    reasoning: str = Field(
        ...,
        description="Обґрунтування рішення в 1–2 реченнях: що показав останній крок і чому обрано саме цю дію.",
    )

    @model_validator(mode="after")
    def check_action_consistency(self):
        # модель іноді повертає суперечливий об'єкт — відсікаємо його тут
        if self.action == "finish" and not (self.final_answer and self.final_answer.strip()):
            raise ValueError("Для action='finish' потрібно заповнити final_answer")
        if self.action == "replan" and not self.updated_plan:
            raise ValueError("Для action='replan' потрібно заповнити updated_plan (непорожній список)")
        return self


class PlanExecuteState(TypedDict):
    task: str                                    # вихідна задача клієнта
    plan: list[str]                              # кроки плану (replanner може замінити)
    current_step_idx: int                        # який крок виконувати наступним
    past_steps: Annotated[list, operator.add]    # результати виконаних кроків (ДОПИСУЮТЬСЯ)
    replan_count: int                            # скільки разів переписували план
    response: str                                # фінальна відповідь


# ---------------------------------------------------------------- допоміжні функції

def strip_numbering(step: str) -> str:
    """Прибирає нумерацію, яку модель могла дописати на початку кроку («Крок 1 —», «1.»)."""
    return re.sub(r"^\s*(?:Крок\s*\d+\s*[:.)\-–—]?|\d+\s*[.)])\s*", "", step, flags=re.IGNORECASE)


def is_assumption(step: str) -> bool:
    """Крок-припущення нічого не рахує, його можна прийняти без виклику моделі."""
    return step.lstrip().casefold().startswith("припущення")


def format_past_steps(past_steps: list) -> str:
    """Текстовий перелік виконаних кроків і їхніх результатів для промптів."""
    if not past_steps:
        return "(поки що нічого не виконано)"
    return "\n".join(
        f"Крок {i}: {s['step']}\n  Результат: {s['result']}"
        for i, s in enumerate(past_steps, 1)
    )


def describe_tools(tools) -> str:
    """Опис tools для планувальника: назва, docstring і опис КОЖНОГО аргументу.

    Спочатку я давав лише назви аргументів, і planner писав annual_rate=0.12 замість 12,
    бо не бачив, що ставка у відсотках. Тепер він бачить description полів.
    """
    lines = []
    for t in tools:
        args = "\n".join(
            f"    * {name} ({spec.get('type', '?')}): {spec.get('description', '')}"
            for name, spec in t.args.items()
        )
        lines.append(f"- {t.name}: {' '.join(t.description.split())}\n  Аргументи:\n{args}")
    return "\n".join(lines)


def call_with_retries(structured_llm, prompt, what: str, attempts: int = 3):
    """Виклик with_structured_output з повтором: модель іноді повертає None або кривий JSON.

    Якщо відповідь не пройшла валідацію, у наступну спробу дописуємо текст помилки —
    інакше модель отримує той самий промпт і повторює ту саму помилку
    (так було з replan без updated_plan: тричі поспіль).
    """
    last_error = None
    current_prompt = prompt
    for attempt in range(1, attempts + 1):
        try:
            result = structured_llm.invoke(current_prompt)
        except Exception as e:      # кривий JSON, помилка розбору, суперечливий об'єкт
            log.warning("%s: спроба %s не вдалася: %s", what, attempt, e)
            last_error = e
            current_prompt = (
                f"{prompt}\n\nУВАГА: твоя попередня відповідь була некоректною: {e}\n"
                "Виправ саме цю помилку й відповідай ще раз."
            )
            continue
        if result is not None:
            return result
        log.warning("%s: спроба %s повернула None", what, attempt)
    raise RuntimeError(f"{what}: модель тричі поспіль не повернула коректну відповідь") from last_error


PLANNER_PROMPT = """Ти планувальник фінансового асистента банку. Склади план розв'язання задачі клієнта.

Доступні інструменти. Виконавець зможе зробити лише те, що вміють вони:
{tools_description}

Вимоги до кроків:
1. Один крок — рівно одна дія: один виклик одного інструмента, або одне порівняння, або одне припущення. Якщо потрібно кілька викликів (кілька сум, кілька тикерів), кожен виклик — окремий крок. Не об'єднуй кілька викликів в одному кроці.
2. У кожному кроці вже вказані конкретні числа: сума, ставка, термін.
3. Якщо крок використовує результат попереднього, назви його за змістом (наприклад, «сума на депозиті з розрахунку вище»), а не за номером кроку.
4. Кожен крок має виконуватися одним із доступних інструментів, бути простим порівнянням або бути припущенням.
5. Останній крок — порівняння результатів і висновок. У висновку перелічи всі припущення з плану.
6. НЕ нумеруй кроки в тексті: не починай їх із «Крок 1», «1.» тощо. Нумерацію додасть програма.

Правила щодо відсутніх даних:
1. Спочатку перевір, чи значення є в задачі або чи його може дати інструмент (наприклад, дохідність акцій дає stock_price, довідкові ставки ОВДП і податки — knowledge_search, якщо він є серед інструментів). Тоді бери його звідти.
2. Якщо значення немає ні в задачі, ні в інструментах, не видавай його за факт. Заборонено посилатися на «поточні», «офіційні» чи «середні по країні» дані з власної пам'яті.
3. У такому випадку додай окремий крок-припущення ПЕРЕД кроком, який це значення використовує. Формат кроку: «ПРИПУЩЕННЯ: <що саме> = <значення>. Причина: <чому цього немає в задачі й інструментах>. Це умовне значення для розрахунку, а не фактичні дані; клієнт може його уточнити.»
4. Наступні кроки посилаються на це припущення, а не підставляють число знову як нове.
5. Якщо частота нарахування відсотків не вказана: для банківського депозиту прийми щомісячну (compounds_per_year=12), для інструментів, дохідність яких уже річна (акції, ОВДП), прийми 1. Познач це окремим кроком ПРИПУЩЕННЯ за тим самим форматом.

Задача клієнта:
{task}"""


EXECUTOR_PROMPT = """Загальна задача клієнта:
{task}

Уже виконані кроки та їхні результати:
{done}

Поточний крок (№{num} з {total}):
{step}

Правила виконання:
1. Виконай ТІЛЬКИ поточний крок. Не виконуй наступні кроки плану й не роби підсумків раніше за час.
2. Числа з попередніх кроків бери з наведених вище результатів, не вигадуй їх і не перераховуй у голові.
3. Значення з кроків-припущень уже затверджені планом: використовуй їх із наведених результатів і не став клієнтові запитань про них.
4. Відповідь дай коротко: результат кроку з точними числами."""


REPLANNER_PROMPT = """Ти реплановщик фінансового асистента банку. Після кожного виконаного кроку ти вирішуєш, що робити далі.

Задача клієнта:
{task}

Виконані кроки та їхні результати:
{done}

Кроки, які ще НЕ виконано:
{remaining}

Перепланувань уже було: {replan_count} із {max_replans} можливих.

Обери одну дію:
- continue: останній крок виконано успішно (є конкретні числа, немає помилок), і решта плану досі актуальна. Дозволено ЛИШЕ тоді, коли є невиконані кроки.
- replan: останній крок не вдався (помилка інструмента, повідомлення з ⚠️, результат без потрібних чисел) або результати показали, що решту плану треба змінити. У updated_plan дай ЛИШЕ нові невиконані кроки, виконані не повторюй. Правила для кроків ті самі: одна дія на крок, конкретні числа, відсутні дані — окремий крок ПРИПУЩЕННЯ, без нумерації, посилання на результати за змістом.
- finish: усі кроки виконано або даних уже достатньо для відповіді. Заповни final_answer.

Якщо невиконаних кроків немає, обирай finish.

Вимоги до final_answer: українською; усі числа лише з результатів виконаних кроків; прості дії над ними покажи формулою; перелічи всі припущення й назви висновки, які від них залежать; для акцій згадай ризик (волатильність) і що минула дохідність не гарантує майбутньої; нагадай, що дані демонстраційні."""


def should_continue(state: PlanExecuteState) -> str:
    """Маршрутизатор після replanner: 'execute' або 'finish'."""
    if state.get("response"):
        return "finish"
    if state["replan_count"] > MAX_REPLANS:      # страховка
        return "finish"
    if state["current_step_idx"] >= len(state["plan"]):
        return "finish"
    return "execute"


# ---------------------------------------------------------------- граф

def build_plan_execute_graph(llm, executor_agent, tools):
    """Збирає граф Plan-and-Execute.

    llm            — модель для planner і replanner (structured output)
    executor_agent — скомпільований ReAct-агент із захистами, який виконує окремі кроки
    tools          — інструменти executor'а (їхній опис отримує planner)
    """
    planner_llm = llm.with_structured_output(Plan, method="function_calling")
    replanner_llm = llm.with_structured_output(ReplanDecision, method="function_calling")
    tools_description = describe_tools(tools)

    def make_plan(task: str) -> Plan:
        """Просить модель скласти план задачі."""
        plan = call_with_retries(planner_llm, PLANNER_PROMPT.format(tools_description=tools_description, task=task), "planner")
        plan.steps = [strip_numbering(s) for s in plan.steps]
        return plan

    def planner_node(state: PlanExecuteState) -> dict:
        """Вузол планувальника: складає план і скидає лічильники."""
        plan = make_plan(state["task"])
        log.info("план із %s кроків: %s", len(plan.steps), plan.goal)
        trajectory.current().log_step("plan", plan.goal, steps=plan.steps)
        return {"plan": plan.steps, "current_step_idx": 0, "replan_count": 0}

    def executor_node(state: PlanExecuteState) -> dict:
        """Вузол виконавця: виконує ОДИН поточний крок плану через executor_agent."""
        idx = state["current_step_idx"]
        step = state["plan"][idx]
        log.info("executor: крок %s/%s: %s", idx + 1, len(state["plan"]), step[:100])

        # Крок-припущення нічого не рахує: записуємо його без виклику моделі (економія + модель не «забігає вперед»)
        if is_assumption(step):
            trajectory.current().log_step("assumption", step)
            return {
                "past_steps": [{"step": step, "result": f"Припущення прийнято без розрахунку: {step}"}],
                "current_step_idx": idx + 1,
            }

        # executor_agent нічого не пам'ятає між кроками, тому передаємо йому задачу,
        # результати попередніх кроків і лише поточний крок
        prompt = EXECUTOR_PROMPT.format(
            task=state["task"], done=format_past_steps(state["past_steps"]),
            num=idx + 1, total=len(state["plan"]), step=step,
        )
        out = executor_agent.invoke(fresh_guard_state(prompt))

        # останнє повідомлення — результат кроку; past_steps дописується (редьюсер operator.add)
        return {
            "past_steps": [{"step": step, "result": out["messages"][-1].content}],
            "current_step_idx": idx + 1,
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        """Вузол реплановщика: після кожного кроку вирішує, що робити далі."""
        idx = state["current_step_idx"]
        remaining = state["plan"][idx:]          # кроки, які ще НЕ виконано

        prompt = REPLANNER_PROMPT.format(
            task=state["task"],
            done=format_past_steps(state["past_steps"]),
            remaining="\n".join(f"- {s}" for s in remaining) if remaining else "(немає)",
            replan_count=state["replan_count"],
            max_replans=MAX_REPLANS,
        )
        try:
            decision = call_with_retries(replanner_llm, prompt, "replanner")
        except RuntimeError as e:
            # replanner так і не відповів коректно — не валимо весь граф через це:
            # якщо кроки ще є, просто йдемо далі за планом, інакше віддаємо результат останнього кроку
            log.error("%s — продовжую без рішення replanner'а", e)
            trajectory.current().log_step("decision", f"fallback: {e}", action="fallback")
            if remaining:
                return {}
            return {"response": state["past_steps"][-1]["result"]}
        log.info("replanner: %s (%s)", decision.action, decision.reasoning)
        trajectory.current().log_step("decision", decision.reasoning, action=decision.action)

        if decision.action == "finish":
            return {"response": decision.final_answer}

        if decision.action == "replan":
            if state["replan_count"] >= MAX_REPLANS:
                log.warning("досягнуто ліміт перепланувань")
                warning = f"⚠️ Досягнуто ліміт перепланувань ({MAX_REPLANS}). Остаточну відповідь скласти не вдалося."
                return {"response": f"{warning}\n\nЩо вдалося виконати:\n{format_past_steps(state['past_steps'])}"}
            new_steps = [strip_numbering(s) for s in decision.updated_plan]
            # виконані кроки лишаються на місці, тому current_step_idx і далі вказує на перший новий крок.
            # Якби написати просто plan = new_steps, індекс показував би «в нікуди» і кроки пропустились би
            return {
                "plan": state["plan"][:idx] + new_steps,
                "replan_count": state["replan_count"] + 1,
            }

        # continue
        if not remaining:
            # кроків не залишилось, а відповіді немає: беремо результат останнього кроку, щоб клієнт не отримав порожнечу
            return {"response": state["past_steps"][-1]["result"]}
        return {}

    builder = StateGraph(PlanExecuteState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("replanner", replanner_node)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", should_continue, {"execute": "executor", "finish": END})
    return builder.compile()


def initial_state(task: str) -> dict:
    """Початковий state для запуску Plan-and-Execute."""
    return {"task": task, "plan": [], "current_step_idx": 0, "past_steps": [], "replan_count": 0, "response": ""}
