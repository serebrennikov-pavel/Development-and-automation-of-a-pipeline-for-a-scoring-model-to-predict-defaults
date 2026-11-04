"""Модульные тесты функций конструирования признаков (Feature Engineering)."""

import numpy as np
import pandas as pd
import pytest

from credit_scoring.config import BILL_AMOUNT_COLUMNS, PAY_AMOUNT_COLUMNS
from credit_scoring.features.build_features import (
    add_age_bins,
    add_delinquency_features,
    add_payment_aggregates,
    add_payment_ratio_features,
    add_utilization_features,
    build_features,
)


def _single_client(**overrides) -> pd.DataFrame:
    row = {
        "LIMIT_BAL": 100_000,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 30,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 10_000,
        "BILL_AMT2": 20_000,
        "BILL_AMT3": 30_000,
        "BILL_AMT4": 40_000,
        "BILL_AMT5": 50_000,
        "BILL_AMT6": 60_000,
        "PAY_AMT1": 1_000,
        "PAY_AMT2": 2_000,
        "PAY_AMT3": 3_000,
        "PAY_AMT4": 4_000,
        "PAY_AMT5": 5_000,
        "PAY_AMT6": 6_000,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_payment_aggregates_are_correct():
    df = add_payment_aggregates(_single_client())
    assert df.loc[0, "PAY_AMT_mean"] == pytest.approx(
        np.mean([1_000, 2_000, 3_000, 4_000, 5_000, 6_000])
    )
    assert df.loc[0, "PAY_AMT_max"] == 6_000
    assert df.loc[0, "PAY_AMT_min"] == 1_000
    assert df.loc[0, "BILL_AMT_mean"] == pytest.approx(
        np.mean([10_000, 20_000, 30_000, 40_000, 50_000, 60_000])
    )


def test_utilization_uses_credit_limit():
    df = add_utilization_features(_single_client(LIMIT_BAL=200_000))
    expected = np.mean([10_000, 20_000, 30_000, 40_000, 50_000, 60_000]) / 200_000
    assert df.loc[0, "UTILIZATION_mean"] == pytest.approx(expected)


def test_utilization_handles_zero_limit():
    df = add_utilization_features(_single_client(LIMIT_BAL=0))
    assert np.isfinite(df.loc[0, "UTILIZATION_mean"])


def test_delinquency_features_count_overdue_months():
    df = add_delinquency_features(_single_client(PAY_0=2, PAY_3=1, PAY_6=-1))
    assert df.loc[0, "DELINQUENCY_COUNT"] == 2
    assert df.loc[0, "MAX_DELINQUENCY"] == 2


def test_payment_ratio_is_finite_and_clipped():
    df = add_payment_ratio_features(_single_client(**{c: 0 for c in BILL_AMOUNT_COLUMNS}))
    assert np.isfinite(df.loc[0, "PAY_RATIO_mean"])
    df = add_payment_ratio_features(
        _single_client(
            **{c: 100 for c in BILL_AMOUNT_COLUMNS},
            **{c: 100_000 for c in PAY_AMOUNT_COLUMNS},
        )
    )
    assert df.loc[0, "PAY_RATIO_mean"] <= 10.0


def test_age_bins_labels():
    df = add_age_bins(pd.DataFrame({"AGE": [20, 30, 40, 50, 70]}))
    assert list(df["AGE_GROUP"]) == ["18-25", "26-35", "36-45", "46-60", "60+"]


def test_build_features_adds_all_model_columns(valid_df):
    from credit_scoring.features.build_features import MODEL_FEATURES

    featured = build_features(valid_df)
    for column in MODEL_FEATURES:
        assert column in featured.columns
    assert not featured[MODEL_FEATURES].isna().any().any()


def test_input_dataframe_is_not_mutated(valid_df):
    snapshot = valid_df.copy(deep=True)
    build_features(valid_df)
    pd.testing.assert_frame_equal(valid_df, snapshot)
