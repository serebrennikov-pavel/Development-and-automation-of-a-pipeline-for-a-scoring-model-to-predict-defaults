"""Общие фикстуры pytest для всех тестовых модулей."""

import numpy as np
import pandas as pd
import pytest

from credit_scoring.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET_COLUMN,
)

RNG = np.random.default_rng(42)


def make_valid_rows(n: int = 50) -> pd.DataFrame:
    """Генерирует небольшой датафрейм, удовлетворяющий всем правилам схемы валидации."""
    data = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": RNG.integers(10_000, 500_000, n),
        "SEX": RNG.integers(1, 3, n),
        "EDUCATION": RNG.integers(1, 5, n),
        "MARRIAGE": RNG.integers(1, 4, n),
        "AGE": RNG.integers(21, 70, n),
    }
    for name in PAY_STATUS_COLUMNS:
        data[name] = RNG.integers(-2, 9, n)
    for name in BILL_AMOUNT_COLUMNS:
        data[name] = RNG.integers(-5_000, 300_000, n)
    for name in PAY_AMOUNT_COLUMNS:
        data[name] = RNG.integers(0, 50_000, n)
    data[TARGET_COLUMN] = RNG.integers(0, 2, n)
    return pd.DataFrame(data)


@pytest.fixture()
def valid_df() -> pd.DataFrame:
    """Валидный по схеме Pandera датафрейм с синтетическими данными клиентов."""
    return make_valid_rows()
