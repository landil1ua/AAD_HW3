"""Тести HITL: пауза перед ризиковим tool, approve і reject."""
import json

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from advisor.agents import fresh_guard_state
from advisor.hitl import build_hitl_graph, find_transfer_result, human_review
from advisor.memory import thread_config
from advisor.tools import safe_tools


def make_agent(fake_llm, ibans, amount):
    a, b = ibans
    transfer = AIMessage(content="Переказ очікує підтвердження", tool_calls=[{
        "name": "transfer_funds",
        "args": {"from_account": a, "to_account": b, "amount": amount},
        "id": "call-transfer",
    }])
    # у тестах checkpointer у пам'яті, а не у файлі
    return build_hitl_graph(fake_llm([transfer, AIMessage(content="готово")]), safe_tools, "test prompt").compile(
        checkpointer=InMemorySaver(), interrupt_before=["risky_tools"],
    )


def test_graph_pauses_before_transfer(fake_llm, ibans):
    agent = make_agent(fake_llm, ibans, 15000)
    config = thread_config("t-pause")
    agent.invoke(fresh_guard_state("Переведи 15 000 грн"), config=config)

    assert agent.get_state(config).next == ("risky_tools",)
    assert find_transfer_result(agent, config) is None   # переказу ще не було


def test_approve_executes_transfer(fake_llm, ibans):
    agent = make_agent(fake_llm, ibans, 15000)
    config = thread_config("t-approve")
    agent.invoke(fresh_guard_state("Переведи 15 000 грн"), config=config)

    human_review(agent, config, "approve")
    assert json.loads(find_transfer_result(agent, config))["data"]["transaction_id"].startswith("TX-")


def test_reject_does_not_execute(fake_llm, ibans):
    agent = make_agent(fake_llm, ibans, 40000)
    config = thread_config("t-reject")
    agent.invoke(fresh_guard_state("Переведи 40 000 грн"), config=config)

    human_review(agent, config, "reject", "потрібна верифікація")
    # у ToolMessage — відмова, квитанції немає: tool не виконувався
    assert json.loads(find_transfer_result(agent, config)) == {"status": "rejected", "reason": "потрібна верифікація"}
