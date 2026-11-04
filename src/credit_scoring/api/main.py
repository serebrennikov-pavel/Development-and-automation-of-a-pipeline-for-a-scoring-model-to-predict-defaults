"""Веб-сервис FastAPI для инференса скоринговой PD-модели предсказания дефолта.

Эндпоинты:
    GET  /health         - проверка работоспособности сервиса и статуса загрузки модели
    POST /predict        - предсказание класса дефолта и его вероятности для одного клиента
    POST /predict/batch  - пакетное предсказание для списка клиентов

Локальный запуск:
    uvicorn credit_scoring.api.main:app --host 0.0.0.0 --port 8000
"""

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_scoring.config import MODEL_FILE
from credit_scoring.models.predict import load_model, predict_from_dict, predict_proba_df

EXAMPLE_PAYLOAD = {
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


class ClientFeatures(BaseModel):
    """Сырые признаки клиента в формате датасета UCI."""

    LIMIT_BAL: float = Field(..., ge=0, description="Кредитный лимит в новых тайваньских долларах")
    SEX: int = Field(..., ge=1, le=2, description="1 = мужской, 2 = женский")
    EDUCATION: int = Field(..., ge=1, le=4, description="Код образования 1..4 после очистки")
    MARRIAGE: int = Field(
        ..., ge=0, le=3, description="1 = в браке, 2 = холост/не замужем, 3 = прочее"
    )
    AGE: int = Field(..., ge=18, le=100, description="Возраст клиента в годах")
    PAY_0: int = Field(..., ge=-2, le=9, description="Статус погашения за последний месяц")
    PAY_2: int = Field(..., ge=-2, le=9)
    PAY_3: int = Field(..., ge=-2, le=9)
    PAY_4: int = Field(..., ge=-2, le=9)
    PAY_5: int = Field(..., ge=-2, le=9)
    PAY_6: int = Field(..., ge=-2, le=9)
    BILL_AMT1: float = Field(..., description="Сумма выписки по счёту за последний месяц")
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(..., ge=0, description="Сумма предыдущего платежа")
    PAY_AMT2: float = Field(..., ge=0)
    PAY_AMT3: float = Field(..., ge=0)
    PAY_AMT4: float = Field(..., ge=0)
    PAY_AMT5: float = Field(..., ge=0)
    PAY_AMT6: float = Field(..., ge=0)

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_PAYLOAD]}}


class PredictionResponse(BaseModel):
    """Результат скоринга: бинарный класс дефолта и оценка его вероятности."""

    default_prediction: int = Field(
        ..., description="1 = ожидается дефолт, 0 = дефолт не ожидается"
    )
    default_probability: float = Field(..., ge=0.0, le=1.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает артефакт обученной модели один раз при старте сервиса."""
    model_path = os.environ.get("MODEL_PATH", str(MODEL_FILE))
    app.state.model = load_model(model_path)
    app.state.model_path = model_path
    yield


app = FastAPI(
    title="Credit Scoring PD Model",
    description="Сервис оценки вероятности дефолта клиентов кредитных карт",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Проверка готовности сервиса и наличия загруженной модели в памяти."""
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ClientFeatures) -> dict:
    """Выполняет скоринг одного клиента: возвращает предсказанный класс и вероятность дефолта."""
    try:
        return predict_from_dict(app.state.model, payload.model_dump())
    except Exception as exc:  # noqa: BLE001 - возвращаем ошибки инференса как HTTP 500
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payloads: list[ClientFeatures]) -> list[dict]:
    """Выполняет пакетный скоринг списка клиентов за один запрос (используется мониторингом)."""
    try:
        df = pd.DataFrame([item.model_dump() for item in payloads])
        probabilities = predict_proba_df(app.state.model, df)
        return [
            {"default_prediction": int(p >= 0.5), "default_probability": round(float(p), 6)}
            for p in probabilities
        ]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}") from exc
