"""Интеграционные тесты REST API: проверка /health и /predict через FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

from credit_scoring.models.train import build_pipeline, export_model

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
def client(tmp_path, valid_df, monkeypatch):
    """Клиент TestClient с небольшой моделью, обученной на синтетических данных."""
    from credit_scoring.features.build_features import MODEL_FEATURES, build_features

    featured = build_features(valid_df)
    pipeline = build_pipeline("logistic", random_state=0)
    pipeline.fit(featured[MODEL_FEATURES], featured["default"])
    model_path = export_model(
        pipeline,
        {"roc_auc": 0.5},
        tmp_path / "model.joblib",
        tmp_path / "metrics.json",
    )
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    from credit_scoring.api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_class_and_probability(client):
    response = client.post("/predict", json=RAW_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["default_prediction"] in (0, 1)
    assert 0.0 <= body["default_probability"] <= 1.0


def test_predict_batch(client):
    response = client.post("/predict/batch", json=[RAW_PAYLOAD, RAW_PAYLOAD])
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_predict_rejects_invalid_payload(client):
    broken = dict(RAW_PAYLOAD, SEX=5)
    response = client.post("/predict", json=broken)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    broken = {k: v for k, v in RAW_PAYLOAD.items() if k != "LIMIT_BAL"}
    response = client.post("/predict", json=broken)
    assert response.status_code == 422
