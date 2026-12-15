"""Тесты API с ONNX-бэкендом, A/B-маршрутизацией, теневым предиктором и метриками."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_scoring.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET_COLUMN,
)
from credit_scoring.features.build_features import MODEL_FEATURES, build_features
from credit_scoring.models.train import build_pipeline, export_model
from credit_scoring.nn.export_onnx import export_model_to_onnx
from credit_scoring.nn.train import train_nn_model

PAYLOAD = {
    "LIMIT_BAL": 200000,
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
    "BILL_AMT1": 50000,
    "BILL_AMT2": 48000,
    "BILL_AMT3": 47000,
    "BILL_AMT4": 46000,
    "BILL_AMT5": 45000,
    "BILL_AMT6": 44000,
    "PAY_AMT1": 5000,
    "PAY_AMT2": 5000,
    "PAY_AMT3": 4000,
    "PAY_AMT4": 4000,
    "PAY_AMT5": 4500,
    "PAY_AMT6": 4500,
}


def _synthetic_df(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    data = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.integers(20_000, 500_000, n),
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(21, 70, n),
    }
    for name in PAY_STATUS_COLUMNS:
        data[name] = rng.integers(-2, 9, n)
    for name in BILL_AMOUNT_COLUMNS:
        data[name] = rng.integers(-5_000, 300_000, n)
    for name in PAY_AMOUNT_COLUMNS:
        data[name] = rng.integers(0, 50_000, n)
    data[TARGET_COLUMN] = (np.arange(n) % 3 == 0).astype(int)
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def onnx_artifacts(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("onnx_api")
    df = _synthetic_df()
    nn_dir = tmp_path / "nn"
    train_nn_model(
        df,
        epochs=2,
        batch_size=64,
        hidden_dims=(16, 8),
        patience=2,
        output_dir=nn_dir,
        version="test-onnx-v1",
        device="cpu",
        log_to_mlflow=False,
    )
    onnx_dir = tmp_path / "onnx"
    export_model_to_onnx(nn_dir / "model.pt", onnx_dir / "nn_model.onnx")
    featured = build_features(df)
    sklearn_pipeline = build_pipeline("logistic", random_state=0)
    sklearn_pipeline.fit(featured[MODEL_FEATURES], df[TARGET_COLUMN])
    sklearn_model = export_model(
        sklearn_pipeline,
        {"roc_auc": 0.5},
        tmp_path / "model.joblib",
        tmp_path / "metrics.json",
    )
    return {
        "onnx": onnx_dir / "nn_model.onnx",
        "preprocessor": nn_dir / "preprocessor.joblib",
        "metadata": nn_dir / "metadata.json",
        "sklearn": sklearn_model,
    }


def _configure_onnx(monkeypatch, artifacts, **extra):
    monkeypatch.setenv("MODEL_BACKEND", "onnx")
    monkeypatch.setenv("MODEL_PATH", str(artifacts["onnx"]))
    monkeypatch.setenv("PREPROCESSOR_PATH", str(artifacts["preprocessor"]))
    monkeypatch.setenv("MODEL_METADATA_PATH", str(artifacts["metadata"]))
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


def _client():
    from credit_scoring.api.main import app

    return TestClient(app)


def test_onnx_api_predict_model_info_and_metrics(onnx_artifacts, monkeypatch):
    _configure_onnx(monkeypatch, onnx_artifacts)
    with _client() as client:
        response = client.post("/predict", json=PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert body["default_prediction"] in (0, 1)
        assert 0.0 <= body["default_probability"] <= 1.0
        assert body["model_version"] == "test-onnx-v1"
        assert response.headers["X-Model-Version"] == "test-onnx-v1"

        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["primary"]["backend"] == "onnx"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "credit_scoring_http_requests_total" in metrics.text


def test_ab_routing_and_shadow_deployment(onnx_artifacts, monkeypatch):
    _configure_onnx(
        monkeypatch,
        onnx_artifacts,
        MODEL_VERSION="primary-v1",
        MODEL_B_PATH=str(onnx_artifacts["sklearn"]),
        MODEL_B_BACKEND="sklearn",
        MODEL_B_VERSION="challenger-v2",
        AB_WEIGHT_B="0.5",
        SHADOW_MODEL_PATH=str(onnx_artifacts["sklearn"]),
        SHADOW_MODEL_BACKEND="sklearn",
        SHADOW_VERSION="shadow-v1",
    )
    with _client() as client:
        response_b = client.post("/predict", json=PAYLOAD, headers={"X-AB-Variant": "B"})
        assert response_b.status_code == 200
        assert response_b.json()["variant"] == "B"
        assert response_b.json()["model_version"] == "challenger-v2"

        response_a = client.post("/predict", json=PAYLOAD, headers={"X-AB-Variant": "A"})
        assert response_a.status_code == 200
        assert response_a.json()["variant"] == "A"
        assert response_a.json()["model_version"] == "primary-v1"

        info = client.get("/model-info")
        assert info.json()["ab_enabled"] is True
        assert info.json()["shadow_enabled"] is True

        metrics = client.get("/metrics")
        assert "credit_scoring_shadow_predictions_total" in metrics.text
