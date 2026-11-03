"""FastAPI inference service for the PD (probability of default) model.

Endpoints:
    GET  /health   - service and model status
    POST /predict  - default class + probability for one client

Run locally:
    uvicorn credit_scoring.api.main:app --host 0.0.0.0 --port 8000
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_scoring.config import MODEL_FILE
from credit_scoring.models.predict import load_model, predict_from_dict, predict_proba_df
import pandas as pd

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
    """Raw client features as stored in the UCI dataset."""

    LIMIT_BAL: float = Field(..., ge=0, description="Credit limit in NT dollars")
    SEX: int = Field(..., ge=1, le=2, description="1 = male, 2 = female")
    EDUCATION: int = Field(..., ge=1, le=4, description="1..4 after cleaning")
    MARRIAGE: int = Field(..., ge=0, le=3, description="1 = married, 2 = single, 3 = other")
    AGE: int = Field(..., ge=18, le=100)
    PAY_0: int = Field(..., ge=-2, le=9, description="Repayment status, latest month")
    PAY_2: int = Field(..., ge=-2, le=9)
    PAY_3: int = Field(..., ge=-2, le=9)
    PAY_4: int = Field(..., ge=-2, le=9)
    PAY_5: int = Field(..., ge=-2, le=9)
    PAY_6: int = Field(..., ge=-2, le=9)
    BILL_AMT1: float = Field(..., description="Bill statement amount, latest month")
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(..., ge=0, description="Amount of previous payment")
    PAY_AMT2: float = Field(..., ge=0)
    PAY_AMT3: float = Field(..., ge=0)
    PAY_AMT4: float = Field(..., ge=0)
    PAY_AMT5: float = Field(..., ge=0)
    PAY_AMT6: float = Field(..., ge=0)

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_PAYLOAD]}}


class PredictionResponse(BaseModel):
    """Scoring result: binary decision and calibrated probability."""

    default_prediction: int = Field(..., description="1 = default expected, 0 = no default")
    default_probability: float = Field(..., ge=0.0, le=1.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model artefact once at service startup."""
    model_path = os.environ.get("MODEL_PATH", str(MODEL_FILE))
    app.state.model = load_model(model_path)
    app.state.model_path = model_path
    yield


app = FastAPI(
    title="Credit Scoring PD Model",
    description="Probability-of-default scoring for credit card clients",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Liveness/readiness probe."""
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ClientFeatures) -> dict:
    """Score one client: return the default class and its probability."""
    try:
        return predict_from_dict(app.state.model, payload.model_dump())
    except Exception as exc:  # noqa: BLE001 - surface inference errors as HTTP 500
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payloads: list[ClientFeatures]) -> list[dict]:
    """Score a batch of clients in one request (used by the monitoring job)."""
    try:
        df = pd.DataFrame([item.model_dump() for item in payloads])
        probabilities = predict_proba_df(app.state.model, df)
        return [
            {"default_prediction": int(p >= 0.5), "default_probability": round(float(p), 6)}
            for p in probabilities
        ]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}") from exc
