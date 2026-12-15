"""ReAct-агенти: простий граф і граф із захистами (ліміт кроків, таймаут, детекція повторів)."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from advisor import trajectory
from advisor.config import get_logger

log = get_logger("agents")

MAX_STEPS = 10
TIMEOUT_SEC = 120


# ---------------------------------------------------------------- простий ReAct

def build_react_graph(llm, tools, system_prompt):
    """ReAct-граф без захистів: agent ⇄ tools.

    START → agent → (є tool_calls?) так → tools → agent ...
                                    ні  → END
    """
    llm_bound = llm.bind_tools(tools)

    def agent_node(state: MessagesState) -> dict:
        """Вузол агента: надсилає історію моделі й повертає її відповідь."""
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = llm_bound.invoke(messages)
        log.info("react: відповідь моделі, tool_calls=%s", [tc["name"] for tc in response.tool_calls])
        return {"messages": [response]}     # MessagesState допише це в історію

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")      # це ребро і робить з графа ЦИКЛ
    return builder.compile()


# ---------------------------------------------------------------- ReAct із захистами

class GuardedState(TypedDict):
    messages: Annotated[list, add_messages]   # історія: нові повідомлення ДОПИСУЮТЬСЯ
    step_count: int                           # лічильник кроків: значення ЗАМІНЮЄТЬСЯ
    start_time: float                         # час старту
    last_tool_calls: list                     # виклики tools з попереднього кроку


def fresh_guard_state(question: str) -> dict:
    """Початковий state: нове питання і скинуті лічильники захистів.

    Скидати треба явно: з пам'яттю (checkpointer) state зберігається між питаннями,
    і без цього друге питання почалося б зі step_count першого, а таймаут рахувався б від першого.
    """
    return {
        "messages": [HumanMessage(content=question)],
        "step_count": 0,
        "start_time": time.time(),
        "last_tool_calls": [],
    }


def _stop(text: str, step: int, start_time: float) -> dict:
    """Записує спрацювання захисту й повертає оновлення state з повідомленням-зупинкою."""
    log.warning("спрацював захист: %s", text)
    trajectory.current().log_step("guard", text)
    return {
        "messages": [AIMessage(content=text)],   # без tool_calls, тому tools_condition поведе в END
        "step_count": step,
        "start_time": start_time,
    }


def make_guarded_node(llm_bound, system_prompt, max_steps=MAX_STEPS, timeout_sec=TIMEOUT_SEC):
    """Фабрика: повертає вузол агента з ЗАДАНОЮ моделлю й промптом.

    Внутрішня функція «пам'ятає» llm_bound, system_prompt і ліміти (замикання),
    тому з однієї логіки отримуємо різні агенти: з tools, з RAG, з HITL.
    """

    def guarded_node(state: GuardedState) -> dict:
        tlog = trajectory.current()

        # 0. Результати tools, які ToolNode додав після нашого минулого кроку
        new_results = []
        for m in reversed(state["messages"]):
            if m.type != "tool":
                break
            new_results.append(m)
        for m in reversed(new_results):          # розвертаємо назад у хронологічний порядок
            tlog.log_step("tool_result", m.content, tool=m.name)

        # 1. Номер кроку й час старту (при першому виклику цих полів у state ще немає)
        step = state.get("step_count", 0) + 1
        start_time = state.get("start_time", time.time())
        log.info("крок агента %s/%s", step, max_steps)

        # 2. Ліміт кроків
        if step > max_steps:
            return _stop(f"⚠️ Досягнуто ліміт у {max_steps} кроків.", step, start_time)

        # 3. Таймаут
        if time.time() - start_time > timeout_sec:
            return _stop(f"⚠️ Перевищено ліміт часу: {timeout_sec} с.", step, start_time)

        # 4. Виклик LLM з жорстким обмеженням часу.
        #    Перевірка таймауту до виклику не допоможе, якщо сам виклик зависне (у клієнта свої timeout і retries,
        #    разом вони можуть тривати довше за наш ліміт). Тому запускаємо виклик в окремому потоці
        #    й чекаємо його не довше, ніж лишилось до дедлайну.
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        remaining = timeout_sec - (time.time() - start_time)
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(llm_bound.invoke, messages)
        try:
            response = future.result(timeout=max(remaining, 0))
        except FutureTimeout:
            # відповідь, якщо колись і прийде, буде проігнорована — її заявки на tools не виконаються
            return _stop(f"⚠️ Перевищено ліміт часу: {timeout_sec} с (модель не відповіла вчасно).", step, start_time)
        finally:
            pool.shutdown(wait=False)

        # 5. Детекція повторів: ті самі інструменти з тими самими аргументами, що й минулого разу.
        #    id заявок щоразу нові, тому порівнюємо тільки назву + аргументи;
        #    sort_keys — щоб {"a":1,"b":2} і {"b":2,"a":1} вважались однаковими
        current_calls = [(tc["name"], json.dumps(tc["args"], sort_keys=True)) for tc in response.tool_calls]
        if current_calls and current_calls == state.get("last_tool_calls", []):
            return _stop(
                "⚠️ Виявлено повторний виклик тих самих інструментів із тими самими "
                "аргументами. Зупиняюсь, щоб не зациклитись.",
                step,
                start_time,
            )

        # 6. Журнал: рішення моделі
        tlog.log_step("llm", response.content or "[запит на виклик інструментів]")
        for tc in response.tool_calls:
            tlog.log_step("tool_call", f"Виклик {tc['name']}", tool=tc["name"], args=tc["args"])
        log.info("модель просить tools: %s", [tc["name"] for tc in response.tool_calls] or "немає (фінальна відповідь)")

        # 7. Оновлення state
        return {
            "messages": [response],
            "step_count": step,
            "start_time": start_time,
            "last_tool_calls": current_calls,
        }

    return guarded_node


def build_guarded_graph(llm, tools, system_prompt, max_steps=MAX_STEPS, timeout_sec=TIMEOUT_SEC):
    """Повертає НЕскомпільований builder графа із захистами.

    Builder, а не готовий граф — бо компілювати його треба по-різному:
    без пам'яті, з checkpointer (пам'ять), з interrupt_before (HITL).
    """
    node = make_guarded_node(llm.bind_tools(tools), system_prompt, max_steps, timeout_sec)

    b = StateGraph(GuardedState)
    b.add_node("agent", node)
    b.add_node("tools", ToolNode(tools))
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b
