"""Тест бази знань."""
from advisor.config import KB_DIR
from advisor.knowledge import load_documents


def test_knowledge_base_has_enough_documents():
    assert len(load_documents(KB_DIR)) >= 8   # вимога завдання
