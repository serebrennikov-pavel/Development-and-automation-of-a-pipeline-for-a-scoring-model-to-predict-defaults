"""Конструирование признаков (Feature Engineering) для PD-модели предсказания дефолта.

Все функции являются чистыми (не изменяют входной датафрейм на месте), поэтому их
удобно покрывать модульными тестами и переиспользовать как при обучении, так и при
онлайн-инференсе в сервисе FastAPI.
"""

import numpy as np
import pandas as pd

from credit_scoring.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
)

AGE_BINS = [17, 25, 35, 45, 60, 120]
AGE_LABELS = ["18-25", "26-35", "36-45", "46-60", "60+"]

# Столбцы, подаваемые на вход sklearn-пайплайна (формируются функцией 'build_features').
ENGINEERED_NUMERIC_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    *PAY_STATUS_COLUMNS,
    "PAY_AMT_mean",
    "PAY_AMT_max",
    "PAY_AMT_min",
    "PAY_AMT_std",
    "BILL_AMT_mean",
    "BILL_AMT_max",
    "BILL_AMT_std",
    "UTILIZATION_mean",
    "UTILIZATION_max",
    "DELINQUENCY_COUNT",
    "MAX_DELINQUENCY",
    "PAY_RATIO_mean",
]
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE", "AGE_GROUP"]
MODEL_FEATURES = ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_payment_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегирует 6-месячную историю выставленных счетов и платежей по каждому клиенту."""
    out = df.copy()
    out["PAY_AMT_mean"] = df[PAY_AMOUNT_COLUMNS].mean(axis=1)
    out["PAY_AMT_max"] = df[PAY_AMOUNT_COLUMNS].max(axis=1)
    out["PAY_AMT_min"] = df[PAY_AMOUNT_COLUMNS].min(axis=1)
    out["PAY_AMT_std"] = df[PAY_AMOUNT_COLUMNS].std(axis=1).fillna(0.0)
    out["BILL_AMT_mean"] = df[BILL_AMOUNT_COLUMNS].mean(axis=1)
    out["BILL_AMT_max"] = df[BILL_AMOUNT_COLUMNS].max(axis=1)
    out["BILL_AMT_std"] = df[BILL_AMOUNT_COLUMNS].std(axis=1).fillna(0.0)
    return out


def add_utilization_features(df: pd.DataFrame) -> pd.DataFrame:
    """Коэффициенты утилизации кредитного лимита: отношение суммы счёта к лимиту."""
    out = df.copy()
    limit = df["LIMIT_BAL"].replace(0, np.nan)
    utilization = df[BILL_AMOUNT_COLUMNS].div(limit, axis=0)
    out["UTILIZATION_mean"] = utilization.mean(axis=1).fillna(0.0)
    out["UTILIZATION_max"] = utilization.max(axis=1).fillna(0.0)
    return out


def add_delinquency_features(df: pd.DataFrame) -> pd.DataFrame:
    """Профиль просрочек: как часто и насколько глубоко клиент допускал просрочку."""
    out = df.copy()
    status = df[PAY_STATUS_COLUMNS]
    out["DELINQUENCY_COUNT"] = (status >= 1).sum(axis=1)
    out["MAX_DELINQUENCY"] = status.max(axis=1)
    return out


def add_payment_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Средняя доля погашения счёта (отношение фактического платежа к сумме счёта)."""
    out = df.copy()
    bills = df[BILL_AMOUNT_COLUMNS].abs().replace(0, np.nan)
    ratios = df[PAY_AMOUNT_COLUMNS].to_numpy(dtype=float) / bills.to_numpy(dtype=float)
    valid = np.isfinite(ratios)
    sums = np.where(valid, ratios, 0.0).sum(axis=1)
    counts = valid.sum(axis=1)
    mean_ratio = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    out["PAY_RATIO_mean"] = pd.Series(mean_ratio, index=df.index).clip(0.0, 10.0)
    return out


def add_age_bins(
    df: pd.DataFrame,
    bins: list[int] | None = None,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Разбивает возраст клиента на бизнес-интервалы (биннинг возраста)."""
    out = df.copy()
    bins = bins or AGE_BINS
    labels = labels or AGE_LABELS
    out["AGE_GROUP"] = pd.cut(df["AGE"], bins=bins, labels=labels).astype(str)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Последовательно применяет все этапы Feature Engineering и возвращает новый датафрейм."""
    out = add_payment_aggregates(df)
    out = add_utilization_features(out)
    out = add_delinquency_features(out)
    out = add_payment_ratio_features(out)
    out = add_age_bins(out)
    return out
