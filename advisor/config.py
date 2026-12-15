"""Налаштування: змінні оточення, логування, LLM і ембеддинги."""
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
LOG_DIR = ROOT / "logs"
KB_DIR = ROOT / "knowledge_base"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# .env шукаємо в корені проєкту; у моєму репо з усіма ДЗ курсу він лежить на рівень вище
load_dotenv(ROOT / ".env")
if not os.getenv("OPENROUTER_API_KEY"):
    load_dotenv(ROOT.parent / ".env")


def setup_logging(log_name: str = "advisor", level=logging.INFO) -> None:
    """Налаштовує логування у файл logs/<log_name>.log (детально) і в консоль (лише попередження)."""
    LOG_DIR.mkdir(exist_ok=True)
    root = logging.getLogger("advisor")
    if root.handlers:          # щоб при повторному виклику не дублювались записи
        return
    root.setLevel(level)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    file_handler = logging.FileHandler(LOG_DIR / f"{log_name}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(fmt)
    root.addHandler(console)


def get_logger(name: str) -> logging.Logger:
    """Логер модуля: усі логери пакета є дочірніми до 'advisor'."""
    return logging.getLogger(f"advisor.{name}")


def get_llm():
    """LLM через OpenRouter (API, сумісний з OpenAI)."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek/deepseek-v4-flash"),
        base_url=OPENROUTER_BASE_URL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        timeout=60,       # один запит до моделі не довше 60 с, інакше завислий виклик заблокував би агента назавжди
        max_retries=2,
    )


def get_embeddings():
    """Модель ембеддингів через OpenRouter."""
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "baai/bge-m3"),
        base_url=OPENROUTER_BASE_URL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        check_embedding_ctx_length=False,   # відправляти звичайний текст, а не токени OpenAI (bge-m3 їх не зрозуміє)
    )
