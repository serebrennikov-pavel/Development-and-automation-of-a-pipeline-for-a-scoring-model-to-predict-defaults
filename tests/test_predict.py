"""Тесты вспомогательных функций инференса модели."""

import numpy as np
import pytest

from credit_scoring.models.predict import predict_from_dict, predict_proba_df
from credit_scoring.models.train import build_pipeline

RAW_PAYLOAD = {
    "LIMIT_BAL": 200_000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 34,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 50_000,
    "BILL_AMT2": 48_000,
    "BILL_AMT3": 47_000,
    "BILL_AMT4": 46_000,
    "BILL_AMT5": 45_000,
    "BILL_AMT6": 44_000,
    "PAY_AMT1": 5_000,
    "PAY_AMT2": 5_000,
    "PAY_AMT3": 4_000,
    "PAY_AMT4": 4_000,
    "PAY_AMT5": 4_500,
    "PAY_AMT6": 4_500,
}


@pytest.fixture()
def fitted_model(valid_df):
    from credit_scoring.features.build_features import MODEL_FEATURES, build_features

    featured = build_features(valid_df)
    pipeline = build_pipeline("logistic", random_state=0)
    pipeline.fit(featured[MODEL_FEATURES], featured["default"])
    return pipeline


def test_predict_from_dict_schema(fitted_model):
    result = predict_from_dict(fitted_model, RAW_PAYLOAD)
    assert set(result) == {"default_prediction", "default_probability"}
    assert result["default_prediction"] in (0, 1)
    assert 0.0 <= result["default_probability"] <= 1.0


def test_predict_proba_df_matches_row_count(fitted_model, valid_df):
    raw = valid_df.drop(columns=["default"]).head(7)
    proba = predict_proba_df(fitted_model, raw)
    assert len(proba) == 7
    assert np.isfinite(proba).all()


def test_high_risk_client_scores_higher(fitted_model, valid_df):
    from credit_scoring.features.build_features import MODEL_FEATURES, build_features

    # Обучаем модель на данных, где клиенты с просрочкой всегда уходят в дефолт
    df = valid_df.copy()
    df["default"] = (df["PAY_0"] >= 2).astype(int)
    featured = build_features(df)
    fitted_model.fit(featured[MODEL_FEATURES], featured["default"])

    calm = dict(RAW_PAYLOAD)
    risky = dict(RAW_PAYLOAD, PAY_0=8, PAY_2=8, PAY_3=8, PAY_4=8, PAY_5=8, PAY_6=8)
    assert (
        predict_from_dict(fitted_model, risky)["default_probability"]
        > predict_from_dict(fitted_model, calm)["default_probability"]
    )
