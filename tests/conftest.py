"""Спільні налаштування тестів.

Тести працюють офлайн: замість справжньої LLM — фейкова модель із заздалегідь записаними відповідями.
Так тести швидкі, безкоштовні й щоразу дають однаковий результат.
"""
import logging
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # щоб імпортувався пакет advisor

from advisor.config import setup_logging  # noqa: E402

setup_logging("tests")
log = logging.getLogger("advisor.tests")


def pytest_runtest_logreport(report):
    """Пишемо в logs/tests.log результат кожного тесту."""
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        log.info("%s: %s (%.2f с)", report.nodeid, report.outcome.upper(), report.duration)
        if report.failed:
            log.error("деталі падіння:\n%s", report.longreprtext)


class FakeToolLLM(FakeMessagesListChatModel):
    """Фейкова модель: віддає заздалегідь записані відповіді по черзі."""

    def bind_tools(self, tools, **kwargs):
        return self          # справжня модель прив'язує tools; фейковій це не потрібно


@pytest.fixture
def fake_llm():
    """Фабрика фейкових моделей: fake_llm([AIMessage(...), AIMessage(...)])."""
    return lambda responses: FakeToolLLM(responses=responses)


@pytest.fixture
def ibans():
    """Два валідні тестові IBAN."""
    return "UA903052992990004149123456789", "UA213223130000026007233566001"
