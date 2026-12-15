"""Тести самих tools: формат JSON-відповіді й правильність розрахунків."""
import json

import pytest

from advisor.tools import compound_interest, currency_rate, loan_payment


def call(tool_obj, args: dict) -> dict:
    """Викликає tool і розбирає JSON-відповідь."""
    return json.loads(tool_obj.invoke(args))


def test_compound_interest():
    res = call(compound_interest, {"principal": 100000, "annual_rate": 12, "years": 5, "compounds_per_year": 12})
    assert res["status"] == "ok"
    assert res["data"]["final_amount"] == pytest.approx(181669.67)


def test_loan_payment():
    res = call(loan_payment, {"principal": 200000, "annual_rate": 20, "months": 24})
    assert res["data"]["monthly_payment"] == pytest.approx(10179.16)


def test_loan_payment_zero_rate():
    # окремий випадок: без нього було б ділення на нуль
    res = call(loan_payment, {"principal": 120000, "annual_rate": 0, "months": 12})
    assert res["data"]["monthly_payment"] == 10000


def test_currency_rate():
    res = call(currency_rate, {"from_currency": "usd", "to_currency": "UAH", "amount": 1000})
    assert res["data"]["converted_amount"] == 41500
