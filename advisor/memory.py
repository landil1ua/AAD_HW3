"""Пам'ять агента: SqliteSaver зберігає state після кожного вузла у файл."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from advisor.agents import fresh_guard_state
from advisor.config import get_logger

log = get_logger("memory")


def open_checkpointer(path) -> SqliteSaver:
    """Checkpointer у файлі. check_same_thread=False — LangGraph може звертатися до бази з різних потоків."""
    log.info("відкриваю checkpointer: %s", path)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def thread_config(thread_id: str) -> dict:
    """Конфіг розмови: thread_id — «номер розмови» (різні клієнти = різні thread_id)."""
    return {"configurable": {"thread_id": thread_id}}


def ask(agent, question: str, thread_id: str) -> str:
    """Ставить питання агенту в межах розмови thread_id і повертає текст відповіді."""
    log.info("[%s] питання: %s", thread_id, question)
    # передаємо тільки НОВЕ питання: add_messages допише його до збереженої історії
    result = agent.invoke(fresh_guard_state(question), config=thread_config(thread_id))
    answer = result["messages"][-1].content
    log.info("[%s] відповідь: %s", thread_id, answer[:150].replace("\n", " "))
    return answer
