"""Інструменти: синтетичні дані, Pydantic-схеми та функції-tools.

Кожен tool складається з трьох шарів:
1) схема перевіряє вхід ще ДО виклику функції (невалідні дані до розрахунку не доходять);
2) функція рахує, а docstring підказує моделі, КОЛИ її викликати;
3) відповідь — JSON {"status": "ok", "data": {...}} або {"status": "error", "error": "..."}.
"""
import functools
import json
import re
import uuid

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from advisor.config import get_logger

log = get_logger("tools")

# ---------------------------------------------------------------- синтетичні дані

# Синтетичні курси: скільки гривень коштує 1 одиниця валюти
MOCK_RATES_UAH = {"UAH": 1.0, "USD": 41.5, "EUR": 45.0, "GBP": 52.0, "PLN": 10.4}

# Синтетичні дані: ціна в USD, середня річна дохідність за 5 років (%), волатильність (%)
MOCK_STOCKS = {
    "AAPL":  {"name": "Apple",     "price_usd": 230.0, "avg_annual_return_pct": 18.0, "volatility_pct": 28.0},
    "MSFT":  {"name": "Microsoft", "price_usd": 450.0, "avg_annual_return_pct": 20.0, "volatility_pct": 25.0},
    "GOOGL": {"name": "Alphabet",  "price_usd": 175.0, "avg_annual_return_pct": 15.0, "volatility_pct": 30.0},
    "NVDA":  {"name": "NVIDIA",    "price_usd": 140.0, "avg_annual_return_pct": 45.0, "volatility_pct": 55.0},
}

# Демо-ліміт ДемоБанку на одну операцію переказу
MAX_TRANSFER_UAH = 50_000


# ---------------------------------------------------------------- схеми

class CompoundInterestInput(BaseModel):
    """Вхідні дані для розрахунку складних відсотків"""
    principal: float = Field(..., gt=0, description="Сума внеску в гривнях, більше 0")
    annual_rate: float = Field(..., ge=0, le=100, description="Річна відсоткова ставка у відсотках (12 = 12%), від 0 до 100")
    years: int = Field(..., ge=1, le=30, description="Кількість років внеску (від 1 до 30 років)")
    compounds_per_year: int = Field(..., description="Частота капіталізації внеску на рік (1, 4, 12, 365)")

    @field_validator("compounds_per_year")
    @classmethod
    def check_compounds_per_year(cls, compounds: int) -> int:
        if compounds not in (1, 4, 12, 365):
            raise ValueError(f"Невідповідність {compounds} встановленій частоті капіталізації (1, 4, 12, 365)")
        return compounds


class LoanPaymentInput(BaseModel):
    """Вхідні дані для розрахунку суми щомісячного платежу за кредитом"""
    principal: float = Field(..., gt=0, description="Сума кредиту в гривнях, більше 0")
    annual_rate: float = Field(..., ge=0, le=100, description="Річна відсоткова ставка у відсотках (12 = 12%), від 0 до 100")
    months: int = Field(..., ge=1, le=360, description="Строк кредиту в місяцях (від 1 до 360 місяців)")


class CurrencyRateInput(BaseModel):
    """Вхідні дані для конвертації з однієї валюти в іншу. Код валюти ISO-4217 (UAH, USD, EUR, GBP, PLN)"""
    from_currency: str = Field(..., description="Код валюти ISO-4217, з якої конвертуємо (UAH, USD, EUR, GBP, PLN)")
    to_currency: str = Field(..., description="Код валюти ISO-4217, у яку конвертуємо (UAH, USD, EUR, GBP, PLN)")
    amount: float = Field(..., gt=0, description="Сума для конвертації, більше 0")

    @field_validator("from_currency", "to_currency")
    @classmethod
    def check_currency_code(cls, currency_code: str) -> str:
        code = currency_code.strip().upper()
        if code not in MOCK_RATES_UAH:
            allowed = ", ".join(MOCK_RATES_UAH)
            raise ValueError(f"Невідомий код валюти '{currency_code}'. Допустимі: {allowed}")
        return code


class InflationAdjustInput(BaseModel):
    """Вхідні дані для розрахунку реальної вартості суми з урахуванням інфляції"""
    amount: float = Field(..., gt=0, description="Сума в гривнях, реальну вартість якої потрібно визначити (більше 0)")
    annual_inflation: float = Field(..., ge=0, le=100, description="Середньорічна інфляція у відсотках, від 0 до 100 (наприклад, 8 означає 8%)")
    years: int = Field(..., ge=1, le=30, description="Кількість років, за які діє інфляція, від 1 до 30")


class StockPriceInput(BaseModel):
    """Вхідні дані для отримання інформації про акцію за тикером"""
    ticker: str = Field(..., description="Біржовий тикер компанії, наприклад AAPL (Apple), MSFT, GOOGL, NVDA")

    @field_validator("ticker")
    @classmethod
    def check_ticker(cls, ticker: str) -> str:
        code = ticker.strip().upper()
        if code not in MOCK_STOCKS:
            allowed = ", ".join(MOCK_STOCKS)
            raise ValueError(f"Невідомий тикер '{ticker}'. Допустимі: {allowed}")
        return code


class TransferFundsInput(BaseModel):
    """Вхідні дані для переказу коштів між рахунками"""
    from_account: str = Field(..., description="IBAN рахунку відправника (Україна): UA і 27 цифр, наприклад UA903052992990004149123456789")
    to_account: str = Field(..., description="IBAN рахунку отримувача (Україна): UA і 27 цифр, наприклад UA213223130000026007233566001")
    amount: float = Field(..., gt=0, le=MAX_TRANSFER_UAH, description=f"Сума переказу в гривнях, більше 0 і не більше {MAX_TRANSFER_UAH}")

    @field_validator("from_account", "to_account")
    @classmethod
    def check_iban(cls, account: str) -> str:
        iban = account.replace(" ", "").upper()
        # re.ASCII: без нього \d пропускає й «нестандартні» цифри (арабські тощо)
        if not re.fullmatch(r"UA\d{27}", iban, flags=re.ASCII):
            raise ValueError("Невірний формат IBAN: очікується UA і 27 цифр (разом 29 символів)")
        return iban

    @model_validator(mode="after")
    def check_different_accounts(self):
        # правило для двох полів одразу, тому model_validator, а не field_validator
        if self.from_account == self.to_account:
            raise ValueError("Рахунок відправника і рахунок отримувача збігаються")
        return self


# ---------------------------------------------------------------- допоміжні функції

def ok(data: dict) -> str:
    """Формує успішну JSON-відповідь tool."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def err(e: Exception) -> str:
    """Формує неуспішну JSON-відповідь tool."""
    return json.dumps({"status": "error", "error": str(e)}, ensure_ascii=False)


def log_tool_call(func):
    """Декоратор: пише в лог кожен виклик tool з аргументами й результатом.

    Ставиться ПІД @tool, тобто обгортає саму функцію. Помилки валідації сюди не доходять:
    їх ловить схема ще до виклику, а ToolNode повертає текст помилки моделі.
    """
    @functools.wraps(func)
    def wrapper(**kwargs):
        log.info("виклик %s %s", func.__name__, kwargs)
        result = func(**kwargs)
        log.info("результат %s: %s", func.__name__, result)
        return result
    return wrapper


# ---------------------------------------------------------------- tools

@tool(args_schema=CompoundInterestInput)
@log_tool_call
def compound_interest(principal: float, annual_rate: float, years: int, compounds_per_year: int) -> str:
    """Розраховує складний відсоток за вхідними даними банківського внеску.
    Використовуй, коли клієнт питає, скільки грошей буде на депозиті через N років."""
    try:
        # A = P * (1 + r/n)^(n*t), ставку переводимо з відсотків у частки
        final_amount = round(
            principal * (1 + (annual_rate / 100) / compounds_per_year) ** (compounds_per_year * years), 2
        )
        interest_earned = round(final_amount - principal, 2)
        return ok({"final_amount": final_amount, "interest_earned": interest_earned})
    except Exception as e:
        return err(e)


@tool(args_schema=LoanPaymentInput)
@log_tool_call
def loan_payment(principal: float, annual_rate: float, months: int) -> str:
    """Розраховує суму щомісячного (ануїтетного) платежу за кредитом.
    Використовуй, коли клієнт питає, скільки йому потрібно платити кожен місяць."""
    try:
        if annual_rate == 0:
            # безвідсоткова розстрочка: у формулі ануїтету знаменник став би нулем
            monthly_payment = round(principal / months, 2)
        else:
            r = annual_rate / 12 / 100          # місячна ставка в частках
            monthly_payment = round(principal * r / (1 - (1 + r) ** (-months)), 2)
        # платіж уже округлений, як його реально списує банк, тому total рахуємо від нього
        total_paid = round(monthly_payment * months, 2)
        overpayment = round(total_paid - principal, 2)
        return ok({"monthly_payment": monthly_payment, "total_paid": total_paid, "overpayment": overpayment})
    except Exception as e:
        return err(e)


@tool(args_schema=CurrencyRateInput)
@log_tool_call
def currency_rate(from_currency: str, to_currency: str, amount: float) -> str:
    """Перераховує суму в іншу валюту.
    Використовуй, коли клієнт просить конвертувати суму з однієї валюти в іншу."""
    try:
        in_uah = amount * MOCK_RATES_UAH[from_currency]  # перерахунок через гривню
        converted_amount = round(in_uah / MOCK_RATES_UAH[to_currency], 2)
        rate = round(MOCK_RATES_UAH[from_currency] / MOCK_RATES_UAH[to_currency], 4)
        return ok({
            "rate": rate,
            "converted_amount": converted_amount,
            "from_currency": from_currency,
            "to_currency": to_currency,
        })
    except Exception as e:
        return err(e)


@tool(args_schema=InflationAdjustInput)
@log_tool_call
def inflation_adjust(amount: float, annual_inflation: float, years: int) -> str:
    """Розраховує реальну вартість суми в гривнях у сьогоднішніх грошах
    з урахуванням інфляції та скільки купівельної спроможності вона втратить.

    Використовуй, коли потрібно дізнатися, скільки майбутня сума (наприклад,
    підсумок депозиту) коштуватиме в сьогоднішніх грошах, або оцінити реальний,
    а не номінальний дохід після інфляції.
    """
    try:
        i = annual_inflation / 100
        real_value = amount / (1 + i) ** years
        return ok({"real_value": round(real_value, 2), "purchasing_power_loss": round(amount - real_value, 2)})
    except Exception as e:
        return err(e)


@tool(args_schema=StockPriceInput)
@log_tool_call
def stock_price(ticker: str) -> str:
    """Повертає поточну ціну акції в USD, середню річну дохідність за 5 років
    та волатильність (ризик) для компанії за її тикером.

    Використовуй, коли потрібно оцінити, чи варто вкладати гроші в акції,
    порівняти їх з депозитом чи ОВДП за дохідністю й ризиком, або отримати
    дохідність акції, яку далі можна передати в розрахунок складних відсотків.
    """
    try:
        info = MOCK_STOCKS[ticker]
        return ok({"ticker": ticker, **info})
    except Exception as e:
        return err(e)


@tool(args_schema=TransferFundsInput)
@log_tool_call
def transfer_funds(from_account: str, to_account: str, amount: float) -> str:
    """Переказує гроші в гривнях з одного рахунку на інший за IBAN
    і повертає квитанцію про операцію.

    Операція НЕОБОРОТНА. Використовуй, тільки коли клієнт прямо й явно
    попросив виконати переказ конкретної суми між конкретними рахунками.
    Ніколи не викликай цей інструмент за власною ініціативою, для розрахунків,
    порівнянь чи прикладів.
    """
    try:
        # переказ, звісно, фіктивний — повертаємо «квитанцію»
        return ok({
            "transaction_id": f"TX-{uuid.uuid4().hex[:8]}",
            "from_account": from_account,
            "to_account": to_account,
            "amount": amount,
            "state": "completed",
        })
    except Exception as e:
        return err(e)


# Безпечні tools агент викликає сам; transfer_funds — тільки через HITL (advisor/hitl.py)
safe_tools = [compound_interest, loan_payment, currency_rate, inflation_adjust, stock_price]
