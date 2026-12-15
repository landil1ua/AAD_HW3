"""Agentic RAG: база знань у ChromaDB і tool knowledge_search.

Пошук оформлено як ще один tool, тому агент САМ вирішує, коли шукати довідку, а коли рахувати.
"""
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from advisor.config import get_logger
from advisor.tools import err, ok

log = get_logger("knowledge")


def load_documents(kb_dir) -> list:
    """Завантажує документи бази знань: один .md файл = один документ (одна тема)."""
    documents = [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in sorted(Path(kb_dir).glob("*.md"))
    ]
    log.info("завантажено %s документів з %s", len(documents), kb_dir)
    return documents


def build_vectorstore(documents, embeddings, persist_dir, collection_name="finance_knowledge"):
    """Створює (або оновлює) колекцію ChromaDB.

    Постійні id (назва файлу) — повторний запуск перезапише ті самі записи, а не додасть дублі.
    """
    ids = [Path(d.metadata["source"]).stem for d in documents]
    assert len(set(ids)) == len(ids), "id документів мають бути унікальними"

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_dir),
        ids=ids,
    )
    log.info("колекція %s: %s документів", collection_name, vectorstore._collection.count())
    return vectorstore


class KnowledgeSearchInput(BaseModel):
    """Вхідні дані для пошуку у базі знань банку"""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description=(
            "Пошуковий запит природною мовою: повне питання або ключові слова, "
            "наприклад «податок на відсотки за депозитом»"
        ),
    )


def make_knowledge_search(retriever):
    """Створює tool knowledge_search поверх заданого retriever'а (щоб у тестах можна було підставити фейковий)."""

    @tool(args_schema=KnowledgeSearchInput)
    def knowledge_search(query: str) -> str:
        """Шукає відповідь у базі знань банку й повертає релевантні фрагменти
        документів із назвою джерела.

        Використовуй, коли питання стосується правил, фактів і визначень: податки
        на відсотки, гарантії та ліміти за вкладами, ставки й умови ОВДП, терміни
        (наприклад, DTI) та інші довідкові відомості.

        НЕ використовуй для обчислень (складні відсотки, платежі за кредитом,
        конвертація валют, інфляція): для них є окремі інструменти.

        Відповідай лише на основі знайдених фрагментів і називай джерело.
        Фрагменти можуть бути не по темі: якщо серед них немає відповіді,
        скажи, що в базі знань цього немає, і нічого не вигадуй.
        """
        log.info("knowledge_search: %s", query)
        try:
            docs = retriever.invoke(query)
            results = [
                {"source": Path(d.metadata.get("source", "unknown")).name, "content": d.page_content}
                for d in docs
            ]
            log.info("знайдено: %s", [r["source"] for r in results])
            return ok({"results": results})
        except Exception as e:
            log.error("помилка пошуку: %s", e)
            return err(e)

    return knowledge_search


def search_sources(knowledge_search, query: str) -> list:
    """Повертає лише назви знайдених файлів (для перевірки релевантності пошуку)."""
    res = json.loads(knowledge_search.invoke({"query": query}))
    return [r["source"] for r in res["data"]["results"]]
