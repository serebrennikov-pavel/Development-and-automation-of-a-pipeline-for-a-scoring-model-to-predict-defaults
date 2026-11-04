"""Тесты компонентов обучения (препроцессор, пайплайн, стратифицированное разбиение)."""

import numpy as np
import pandas as pd

from credit_scoring.features.build_features import MODEL_FEATURES
from credit_scoring.models.train import (
    build_estimator,
    build_pipeline,
    build_preprocessor,
    build_search,
    split_data,
)


def test_preprocessor_output_is_dense_and_finite(valid_df):
    from credit_scoring.features.build_features import build_features

    featured = build_features(valid_df)
    X = featured[MODEL_FEATURES]
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert isinstance(transformed, np.ndarray)
    assert np.isfinite(transformed).all()
    assert transformed.shape[0] == len(valid_df)


def test_pipeline_fit_and_predict_proba(valid_df):
    from credit_scoring.features.build_features import build_features

    featured = build_features(valid_df)
    X = featured[MODEL_FEATURES]
    y = featured["default"]
    pipeline = build_pipeline("logistic", random_state=0)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X.head(5))[:, 1]
    assert proba.shape == (5,)
    assert ((0.0 <= proba) & (proba <= 1.0)).all()


def test_split_data_is_stratified_and_deterministic(valid_df):
    df = pd.concat([valid_df] * 40, ignore_index=True)  # 2000 строк
    X_train_a, X_test_a, y_train_a, _ = split_data(df, test_size=0.25, random_state=7)
    X_train_b, X_test_b, y_train_b, _ = split_data(df, test_size=0.25, random_state=7)
    assert len(X_test_a) == 500
    assert X_train_a.equals(X_train_b)
    assert abs(y_train_a.mean() - df["default"].mean()) < 0.02


def test_unknown_model_type_raises():
    import pytest

    with pytest.raises(ValueError, match="Unknown model_type"):
        build_estimator("catboost")


def test_build_search_none_returns_pipeline():
    pipeline = build_pipeline("logistic")
    assert build_search(pipeline, "none", None, "logistic") is pipeline
