"""Журнал траєкторії агента (trajectory.json)."""
import json
import time
from collections import Counter

from advisor.config import get_logger

log = get_logger("trajectory")


class TrajectoryLogger:
    """Журнал траєкторії агента: записує кожен крок і зберігає у JSON."""

    # службові поля, які не можна перезаписати через extra
    _RESERVED = {"step", "type", "content", "elapsed_sec"}

    def __init__(self):
        # список кроків і час старту (щоб рахувати, скільки секунд минуло)
        self.steps = []
        self._start = time.perf_counter()

    def log_step(self, step_type: str, content: str, **extra) -> None:
        """Додає крок у журнал.
        step_type — тип кроку: "llm", "tool_call", "tool_result", "guard", "assumption", "decision"
        content   — короткий опис або текст
        extra     — будь-які додаткові поля (наприклад tool="compound_interest", args={...})
        """
        clash = self._RESERVED & extra.keys()
        if clash:
            raise ValueError(f"Ці імена зарезервовані для службових полів: {sorted(clash)}")

        step = {
            "step": len(self.steps) + 1,
            "type": step_type,
            "content": content,
            "elapsed_sec": round(time.perf_counter() - self._start, 2),
            **extra,
        }
        self.steps.append(step)
        # у лог пишемо коротко, повний текст лишається в trajectory.json
        log.info("траєкторія #%s [%s] %s", step["step"], step_type, str(content)[:120].replace("\n", " "))

    def save(self, path) -> None:
        """Зберігає журнал у файл JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.steps, f, ensure_ascii=False, indent=2, default=str)
        log.info("траєкторію збережено: %s (%s кроків)", path, len(self.steps))

    def summary(self) -> dict:
        """Повертає підсумок: скільки кроків, скільки яких типів, які tools викликались, скільки секунд тривало."""
        # dict.fromkeys прибирає дублі й зберігає порядок (set порядок не зберігає)
        tools_used = list(dict.fromkeys(
            s["tool"] for s in self.steps if s["type"] == "tool_call" and "tool" in s
        ))
        return {
            "total_steps": len(self.steps),
            "by_type": dict(Counter(s["type"] for s in self.steps)),
            "tools_used": tools_used,
            "total_sec": self.steps[-1]["elapsed_sec"] if self.steps else 0.0,
        }


# Поточний журнал. Вузли графів пишуть у нього через current(),
# а перед кожним новим запуском викликаємо new_trajectory().
_current = TrajectoryLogger()


def new_trajectory() -> TrajectoryLogger:
    """Починає новий журнал (щоб кроки різних запусків не змішувались)."""
    global _current
    _current = TrajectoryLogger()
    return _current


def current() -> TrajectoryLogger:
    """Повертає поточний журнал."""
    return _current
