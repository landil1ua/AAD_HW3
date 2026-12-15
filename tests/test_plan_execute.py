"""Тести логіки Plan-and-Execute, яку можна перевірити без LLM."""
import pytest
from pydantic import ValidationError

from advisor.plan_execute import ReplanDecision, should_continue


def test_should_continue():
    state = {"task": "t", "plan": ["a", "b", "c"], "current_step_idx": 1,
             "past_steps": [], "replan_count": 0, "response": ""}
    assert should_continue(state) == "execute"
    assert should_continue({**state, "response": "готово"}) == "finish"
    assert should_continue({**state, "current_step_idx": 3}) == "finish"


def test_replan_decision_consistency():
    with pytest.raises(ValidationError):
        ReplanDecision(action="finish", reasoning="все пораховано")   # finish без final_answer
