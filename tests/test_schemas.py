"""Тести валідації Pydantic-схем (класи перевіряємо напряму, без tools)."""
import pytest
from pydantic import ValidationError

from advisor.tools import CompoundInterestInput, CurrencyRateInput, StockPriceInput, TransferFundsInput


def test_compound_interest_valid():
    data = CompoundInterestInput(principal=100000, annual_rate=12, years=5, compounds_per_year=12)
    assert data.years == 5


def test_compound_interest_bad_frequency():
    # дозволено лише 1, 4, 12, 365
    with pytest.raises(ValidationError):
        CompoundInterestInput(principal=100000, annual_rate=12, years=5, compounds_per_year=7)


def test_currency_normalized_and_checked():
    assert CurrencyRateInput(from_currency=" usd ", to_currency="uah", amount=10).from_currency == "USD"
    with pytest.raises(ValidationError):
        CurrencyRateInput(from_currency="BTC", to_currency="UAH", amount=1)


def test_unknown_ticker():
    with pytest.raises(ValidationError):
        StockPriceInput(ticker="XYZ")


def test_iban_bad_format(ibans):
    _, b = ibans
    with pytest.raises(ValidationError):
        TransferFundsInput(from_account="UA123", to_account=b, amount=1000)


def test_transfer_same_accounts(ibans):
    a, _ = ibans
    # це перевіряє model_validator (правило для двох полів)
    with pytest.raises(ValidationError):
        TransferFundsInput(from_account=a, to_account=a, amount=1000)


def test_transfer_limit(ibans):
    a, b = ibans
    with pytest.raises(ValidationError):
        TransferFundsInput(from_account=a, to_account=b, amount=100_000)
