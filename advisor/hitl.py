"""Human-in-the-Loop: transfer_funds виконується лише після рішення оператора.

Граф зупиняється ПЕРЕД вузлом risky_tools (interrupt_before) і зберігає state у checkpointer.
approve — продовжуємо граф як є; reject — підкладаємо ToolMessage з відмовою так,
ніби risky_tools уже відпрацював (as_node), і сам переказ не виконується.
"""
import json
import time

from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from advisor.agents import MAX_STEPS, TIMEOUT_SEC, GuardedState, make_guarded_node
from advisor.config import get_logger
from advisor.tools import transfer_funds

log = get_logger("hitl")

RISKY_TOOLS = {"transfer_funds"}


def route_tools(state: GuardedState) -> str:
    """Роутер після агента: 'risky_tools', 'safe_tools' або END."""
    calls = getattr(state["messages"][-1], "tool_calls", None)
    if not calls:
        return END
    # якщо ХОЧ ОДИН виклик ризиковий — уся відповідь іде через підтвердження
    if any(tc["name"] in RISKY_TOOLS for tc in calls):
        return "risky_tools"
    return "safe_tools"


def build_hitl_graph(llm, safe_tools, system_prompt, max_steps=MAX_STEPS, timeout_sec=TIMEOUT_SEC):
    """Граф з окремою гілкою для ризикованих tools. Повертає НЕскомпільований builder."""
    all_tools = list(safe_tools) + [transfer_funds]
    node = make_guarded_node(llm.bind_tools(all_tools), system_prompt, max_steps, timeout_sec)

    b = StateGraph(GuardedState)
    b.add_node("agent", node)
    b.add_node("safe_tools", ToolNode(safe_tools))
    # страховка: якщо модель усе ж змішає transfer_funds з іншим tool в одній відповіді,
    # ToolNode(all_tools) відповість на ВСІ заявки (API вимагає відповідь на кожну)
    b.add_node("risky_tools", ToolNode(all_tools))
    b.add_edge(START, "agent")
    b.add_conditional_edges(
        "agent",
        route_tools,
        {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END},
    )
    b.add_edge("safe_tools", "agent")
    b.add_edge("risky_tools", "agent")
    return b


def pending_tool_calls(agent, config) -> list:
    """Заявки, які чекають рішення оператора (порожньо, якщо граф не на паузі)."""
    snapshot = agent.get_state(config)
    if snapshot.next != ("risky_tools",):
        return []
    return snapshot.values["messages"][-1].tool_calls


def human_review(agent, config, decision: str, reason: str = "") -> str:
    """Рішення оператора: 'approve' або 'reject'. Повертає текст відповіді агента."""
    if decision not in ("approve", "reject"):
        raise ValueError("decision має бути 'approve' або 'reject'")

    snapshot = agent.get_state(config)
    if snapshot.next != ("risky_tools",):
        raise RuntimeError(
            f"Граф не чекає підтвердження (next={snapshot.next}): нема що схвалювати чи відхиляти"
        )

    pending = snapshot.values["messages"][-1].tool_calls
    log.info("рішення оператора: %s, заявки: %s, причина: %s", decision, pending, reason or "-")

    if decision == "reject":
        rejections = [
            ToolMessage(
                content=json.dumps(
                    {"status": "rejected", "reason": reason or "Відхилено оператором"},
                    ensure_ascii=False,
                ),
                tool_call_id=tc["id"],
                name=tc["name"],
            )
            for tc in pending            # відповідь потрібна на КОЖНУ заявку
        ]
        # start_time скидаємо: оператор міг думати довше за таймаут, і без цього
        # граф одразу після рішення впав би в «перевищено ліміт часу»
        agent.update_state(
            config,
            {"messages": rejections, "start_time": time.time()},
            as_node="risky_tools",       # «вважай, що risky_tools уже відпрацював» — сам tool не запускається
        )
    else:
        agent.update_state(config, {"start_time": time.time()})

    result = agent.invoke(None, config=config)   # None = продовжити з місця зупинки
    answer = result["messages"][-1].content
    log.info("відповідь після рішення: %s", answer[:150].replace("\n", " "))
    return answer


def find_transfer_result(agent, config):
    """Шукає в історії ToolMessage від transfer_funds — доказ, чи виконувався переказ."""
    for m in agent.get_state(config).values["messages"]:
        if m.type == "tool" and m.name == "transfer_funds":
            return m.content
    return None
