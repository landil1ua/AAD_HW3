"""Демонстрації всіх частин завдання на справжній LLM.

Запуск:
    python run_demos.py              # усі демо по черзі
    python run_demos.py react hitl   # лише вибрані

Траєкторії зберігаються в outputs/, логи — у logs/demos.log.
"""
import argparse
import json
import time
import uuid

from advisor import trajectory
from advisor.agents import build_guarded_graph, build_react_graph, fresh_guard_state
from advisor.config import KB_DIR, OUTPUT_DIR, ROOT, get_embeddings, get_llm, get_logger, setup_logging
from advisor.hitl import build_hitl_graph, find_transfer_result, human_review, pending_tool_calls
from advisor.knowledge import build_vectorstore, load_documents, make_knowledge_search, search_sources
from advisor.memory import ask, open_checkpointer, thread_config
from advisor.plan_execute import build_plan_execute_graph, initial_state
from advisor.prompts import HITL_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT, SYSTEM_PROMPT
from advisor.tools import safe_tools

setup_logging("demos")
log = get_logger("demos")

DATA_DIR = ROOT / "data"          # бази (checkpoints, chroma) — не комітимо

# Задача варіанту — дослівно
VARIANT_TASK = ("У мене є 100 000 грн на 5 років. Порівняй три варіанти: депозит під 12% річних, "
                "ОВДП та акції Apple. Що вигідніше?")
# Додатковий банківський сценарій
BANK_TASK = ("Я беру кредит 200 000 грн на 24 місяці під 20% річних. Який буде щомісячний платіж і переплата? "
             "Порівняй переплату з тим, скільки я заробив би, якби поклав ті самі 200 000 грн на депозит "
             "під 14% річних на 2 роки з щомісячною капіталізацією, і оціни обидві суми з поправкою на інфляцію.")

IBAN_A = "UA903052992990004149123456789"
IBAN_B = "UA213223130000026007233566001"


def title(text):
    print("\n" + "=" * 80 + f"\n{text}\n" + "=" * 80)
    log.info("===== %s =====", text)


def last_text(result) -> str:
    return result["messages"][-1].content


# Ресурси створюємо ліниво: RAG потрібен кільком демо, а ембеддинги рахувати двічі нема сенсу
_cache = {}


def llm():
    if "llm" not in _cache:
        _cache["llm"] = get_llm()
    return _cache["llm"]


def knowledge_search():
    if "ks" not in _cache:
        DATA_DIR.mkdir(exist_ok=True)
        vectorstore = build_vectorstore(load_documents(KB_DIR), get_embeddings(), DATA_DIR / "chroma_db")
        _cache["ks"] = make_knowledge_search(vectorstore.as_retriever(search_kwargs={"k": 3}))
    return _cache["ks"]


def rag_tools():
    return safe_tools + [knowledge_search()]


# ---------------------------------------------------------------- демо

def demo_react():
    title("1. ReAct-агент (без захистів)")
    agent = build_react_graph(llm(), safe_tools, SYSTEM_PROMPT)
    questions = [
        "Скільки я отримаю, якщо покладу 100 000 грн під 12% річних на 5 років з щомісячною "
        "капіталізацією, і скільки це буде в сьогоднішніх грошах при інфляції 8%?",
        "Який зараз курс біткоїна до гривні?",                       # даних немає — не вигадувати
        "Скільки я отримаю, якщо покладу гроші на депозит?",        # бракує параметрів — перепитати
    ]
    for q in questions:
        result = agent.invoke({"messages": [fresh_guard_state(q)["messages"][0]]})
        tools_called = [tc["name"] for m in result["messages"] if m.type == "ai" for tc in m.tool_calls]
        print(f"\n❓ {q}\n🔧 tools: {tools_called}\n{last_text(result)}")


def demo_guard():
    title("2. Захисти й траєкторія")
    q = ("Я поклав 100 000 грн на депозит на 5 років під 12% річних із щомісячною "
         "капіталізацією. Інфляція 8% на рік. Який мій реальний дохід?")

    tlog = trajectory.new_trajectory()
    agent = build_guarded_graph(llm(), safe_tools, SYSTEM_PROMPT).compile()
    result = agent.invoke(fresh_guard_state(q))
    tlog.save(OUTPUT_DIR / "trajectory.json")
    print("Звичайний запуск:", tlog.summary())
    print(last_text(result))

    # тимчасово низький ліміт: розрахунки встигають, а крок із фінальною відповіддю блокує захист
    tlog = trajectory.new_trajectory()
    agent = build_guarded_graph(llm(), safe_tools, SYSTEM_PROMPT, max_steps=2).compile()
    result = agent.invoke(fresh_guard_state(q))
    tlog.save(OUTPUT_DIR / "trajectory_guard.json")
    print("\nЗ max_steps=2:", tlog.summary())
    print(last_text(result))


def run_plan_execute(task, trajectory_file):
    """Plan-and-Execute з RAG-агентом як виконавцем (щоб довідку про ОВДП, податки брати з бази)."""
    executor = build_guarded_graph(llm(), rag_tools(), RAG_SYSTEM_PROMPT).compile()
    pe_agent = build_plan_execute_graph(llm(), executor, rag_tools())

    tlog = trajectory.new_trajectory()
    t0 = time.time()
    # recursion_limit: за замовчуванням 25 переходів, а план на ~12 кроків займає 2 переходи на крок
    result = pe_agent.invoke(initial_state(task), config={"recursion_limit": 100})
    elapsed = round(time.time() - t0, 1)
    tlog.save(OUTPUT_DIR / trajectory_file)

    print("План:")
    for i, s in enumerate(result["plan"], 1):
        print(f"  {i}. {s}")
    print(f"\nКроків: {len(result['plan'])}, перепланувань: {result['replan_count']}, час: {elapsed} с")
    print(tlog.summary())
    print("\n" + result["response"])
    return tlog.summary(), elapsed


def demo_plan():
    title("3. Plan-and-Execute: задача варіанту (дослівно)")
    run_plan_execute(VARIANT_TASK, "trajectory_plan_execute.json")
    title("3b. Plan-and-Execute: банківський сценарій (кредит vs депозит)")
    run_plan_execute(BANK_TASK, "trajectory_plan_execute_bank.json")


def demo_compare():
    title("Бонус: ReAct vs Plan-and-Execute на одній задачі")
    react = build_guarded_graph(llm(), rag_tools(), RAG_SYSTEM_PROMPT).compile()
    tlog = trajectory.new_trajectory()
    t0 = time.time()
    result = react.invoke(fresh_guard_state(VARIANT_TASK))
    react_time = round(time.time() - t0, 1)
    react_summary = tlog.summary()
    tlog.save(OUTPUT_DIR / "trajectory_compare_react.json")
    print("ReAct:", react_summary, f"час {react_time} с\n")
    print(last_text(result))

    print("\n--- Plan-and-Execute ---")
    pe_summary, pe_time = run_plan_execute(VARIANT_TASK, "trajectory_compare_plan_execute.json")

    # кількість звернень до LLM: кроки агента ("llm") + рішення replanner'а + 1 виклик planner'а
    react_calls = react_summary["by_type"].get("llm", 0)
    pe_calls = pe_summary["by_type"].get("llm", 0) + pe_summary["by_type"].get("decision", 0) + 1
    comparison = {
        "task": VARIANT_TASK,
        "react": {"time_sec": react_time, "llm_calls": react_calls, "tool_calls": react_summary["by_type"].get("tool_call", 0)},
        "plan_execute": {"time_sec": pe_time, "llm_calls": pe_calls, "tool_calls": pe_summary["by_type"].get("tool_call", 0)},
    }
    with open(OUTPUT_DIR / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print("\nПорівняння:", comparison)


def demo_memory():
    title("4. Пам'ять (SqliteSaver)")
    DATA_DIR.mkdir(exist_ok=True)
    db = DATA_DIR / "checkpoints.db"
    builder = build_guarded_graph(llm(), safe_tools, SYSTEM_PROMPT)
    agent = builder.compile(checkpointer=open_checkpointer(db))

    client = f"client-{uuid.uuid4().hex[:6]}"     # унікальний id, щоб повторний запуск не дописував стару розмову
    print(ask(agent, "Хочу покласти 50 000 грн на депозит під 14% річних на 3 роки, капіталізація щомісячна. Скільки отримаю?", client))
    print("-" * 40)
    print(ask(agent, "А якщо на 5 років?", client))

    snapshot = agent.get_state(thread_config(client))
    print("\nget_state(): повідомлень", len(snapshot.values["messages"]),
          [m.type for m in snapshot.values["messages"]], "next:", snapshot.next)
    for m in snapshot.values["messages"]:
        if m.type == "ai":
            for tc in m.tool_calls:
                print("  ", tc["name"], tc["args"])

    # «перезапуск»: новий екземпляр агента, нове з'єднання з тим самим файлом
    restored = builder.compile(checkpointer=open_checkpointer(db))
    print("\nНовий екземпляр:", ask(restored, "Нагадай, яку суму і під який відсоток я хотів покласти?", client))

    other = f"client-{uuid.uuid4().hex[:6]}"
    print("\nІнший клієнт:", ask(restored, "А якщо на 5 років?", other))


def demo_rag():
    title("5. Agentic RAG")
    ks = knowledge_search()
    for q in ["Який податок на відсотки за депозитом?", "Яка сума вкладу гарантована державою?", "Що таке DTI?"]:
        print(f"пошук: {q} → {search_sources(ks, q)}")

    agent = build_guarded_graph(llm(), rag_tools(), RAG_SYSTEM_PROMPT).compile()
    demos = {
        "тільки RAG": "Як оподатковуються відсотки за депозитом і чи треба подавати декларацію?",
        "тільки tool": "Який щомісячний платіж за кредитом 200 000 грн під 20% річних на 24 місяці?",
        "змішаний": "Покладу 100 000 грн на депозит під 14% річних на 1 рік з щомісячною капіталізацією. "
                    "Скільки я отримаю на руки після сплати податків?",
    }
    for label, q in demos.items():
        tlog = trajectory.new_trajectory()
        answer = last_text(agent.invoke(fresh_guard_state(q)))
        print(f"\n[{label}] tools: {tlog.summary()['tools_used']}\n{answer}")


def demo_hitl():
    title("6. Human-in-the-Loop для transfer_funds")
    DATA_DIR.mkdir(exist_ok=True)
    agent = build_hitl_graph(llm(), rag_tools(), HITL_SYSTEM_PROMPT).compile(
        checkpointer=open_checkpointer(DATA_DIR / "hitl_checkpoints.db"),
        interrupt_before=["risky_tools"],
    )

    for decision, amount, reason in [("approve", 15000, ""),
                                     ("reject", 40000, "Сума перевищує звичний для клієнта ліміт, потрібна верифікація")]:
        print(f"\n--- {decision.upper()} ---")
        config = thread_config(f"transfer-{decision}-{uuid.uuid4().hex[:6]}")
        trajectory.new_trajectory()
        agent.invoke(fresh_guard_state(f"Переведи {amount} грн з мого рахунку {IBAN_A} на рахунок {IBAN_B}."), config=config)
        print("next:", agent.get_state(config).next)
        print("Очікує підтвердження:", pending_tool_calls(agent, config))
        print("\nВідповідь агента:\n" + human_review(agent, config, decision, reason))
        print("\nToolMessage від transfer_funds:", find_transfer_result(agent, config))


DEMOS = {
    "react": demo_react,
    "guard": demo_guard,
    "plan": demo_plan,
    "compare": demo_compare,
    "memory": demo_memory,
    "rag": demo_rag,
    "hitl": demo_hitl,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Демо фінансового асистента")
    parser.add_argument("demos", nargs="*", choices=list(DEMOS) + [[]], default=[],
                        help="які демо запустити (за замовчуванням усі)")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name in (args.demos or list(DEMOS)):
        DEMOS[name]()
