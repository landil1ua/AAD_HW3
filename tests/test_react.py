"""Тести ReAct-циклу та захистів на фейковій моделі."""
import json
import time

from langchain_core.messages import AIMessage, HumanMessage

from advisor.agents import build_guarded_graph, build_react_graph, fresh_guard_state
from advisor.tools import safe_tools

DEPOSIT_ARGS = {"principal": 100000, "annual_rate": 12, "years": 5, "compounds_per_year": 12}


def tool_call_msg(name, args, call_id="call-1"):
    """AIMessage із заявкою на виклик tool (так відповідає справжня модель)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_react_loop(fake_llm):
    llm = fake_llm([
        tool_call_msg("compound_interest", DEPOSIT_ARGS),
        AIMessage(content="Через 5 років буде 181 669,67 грн"),
    ])
    graph = build_react_graph(llm, safe_tools, "test prompt")
    result = graph.invoke({"messages": [HumanMessage(content="Скільки буде на депозиті?")]})

    msgs = result["messages"]
    # повне коло ReAct: питання → заявка → результат tool → фінальна відповідь
    assert [m.type for m in msgs] == ["human", "ai", "tool", "ai"]
    assert json.loads(msgs[2].content)["data"]["final_amount"] == 181669.67


def test_guard_max_steps(fake_llm):
    # модель щоразу просить новий розрахунок, тож зупинити може лише ліміт кроків
    responses = [tool_call_msg("compound_interest", {**DEPOSIT_ARGS, "years": y}, f"call-{y}") for y in range(1, 6)]
    graph = build_guarded_graph(fake_llm(responses), safe_tools, "test prompt", max_steps=3).compile()
    result = graph.invoke(fresh_guard_state("питання"))
    assert "ліміт у 3 кроків" in result["messages"][-1].content


def test_guard_timeout_during_llm_call(fake_llm):
    # модель відповідає довше за ліміт — агент має зупинитися вчасно, а заявку на tool не виконувати
    inner = fake_llm([tool_call_msg("compound_interest", DEPOSIT_ARGS), AIMessage(content="готово")])

    class SlowLLM:
        """Повільна модель: відповідає через 0,3 с (довше за таймаут 0,1 с)."""
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, messages):
            time.sleep(0.3)
            return inner.invoke(messages)

    graph = build_guarded_graph(SlowLLM(), safe_tools, "test prompt", timeout_sec=0.1).compile()
    t0 = time.time()
    result = graph.invoke(fresh_guard_state("питання"))
    assert time.time() - t0 < 0.3          # не чекали, поки «модель» відповість
    assert "ліміт часу" in result["messages"][-1].content
    assert not any(m.type == "tool" for m in result["messages"])


def test_guard_repeat_detection(fake_llm):
    # модель двічі поспіль просить те саме — захист має зупинити цикл
    same = tool_call_msg("compound_interest", DEPOSIT_ARGS)
    graph = build_guarded_graph(fake_llm([same, same, same]), safe_tools, "test prompt").compile()
    result = graph.invoke(fresh_guard_state("питання"))
    assert "повторний виклик" in result["messages"][-1].content
