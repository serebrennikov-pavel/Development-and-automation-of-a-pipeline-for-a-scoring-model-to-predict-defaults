"""Веб-сервис FastAPI для инференса скоринговой PD-модели предсказания дефолта.

Эндпоинты:
    GET  /health         - проверка работоспособности сервиса и статуса загрузки модели
    GET  /model-info     - информация о загруженной модели, A/B и shadow-конфигурации
    GET  /metrics        - Prometheus-метрики
    POST /predict        - предсказание класса дефолта и его вероятности для одного клиента
    POST /predict/batch  - пакетное предсказание для списка клиентов

Локальный запуск:
    uvicorn credit_scoring.api.main:app --host 0.0.0.0 --port 8000
"""

import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from credit_scoring.api.inference import build_predictor_from_env
from credit_scoring.config import DRIFT_DIR
from credit_scoring.monitoring.logging_config import setup_logging
from credit_scoring.monitoring.metrics import (
    SHADOW_DIFF,
    SHADOW_PREDICTIONS,
    observe_prediction,
    observe_request,
    set_model_info,
    update_drift_metrics_from_file,
)

logger = logging.getLogger("credit_scoring.api")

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

KNOWN_PATHS = {"/predict", "/predict/batch", "/health", "/model-info", "/metrics"}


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
    model_version: str = Field(default="unknown", description="Версия модели, выдавшая прогноз")
    variant: str = Field(default="A", description="Вариант A/B-маршрутизации")


def _load_optional_predictor(
    model_env: str,
    backend_env: str,
    preprocessor_env: str,
    version_env: str,
    metadata_env: str,
):
    """Я загружаю второй предиктор только если задана хотя бы одна его переменная окружения."""
    if not os.environ.get(model_env) and not os.environ.get(backend_env):
        return None
    return build_predictor_from_env(
        model_env=model_env,
        backend_env=backend_env,
        preprocessor_env=preprocessor_env,
        version_env=version_env,
        metadata_env=metadata_env,
    )


def _choose_variant(state, forced: str | None, client_id: str | None) -> tuple[str, object]:
    """Я выбираю модель A или B по заголовку или детерминированному хэшу клиента."""
    primary = state.primary
    challenger = getattr(state, "challenger", None)
    weight_b = float(getattr(state, "ab_weight_b", 0.0))
    if challenger is None or weight_b <= 0.0:
        return "A", primary
    if forced:
        value = forced.strip().upper()
        if value == "B":
            return "B", challenger
        if value == "A":
            return "A", primary
    key = client_id or "anon"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < weight_b:
        return "B", challenger
    return "A", primary


def _run_shadow(
    shadow, payload: dict, primary_probability: float, primary_version: str, request_id: str
) -> None:
    """Я запускаю теневой предиктор в фоне и логирую расхождение с основным ответом."""
    if shadow is None:
        return
    try:
        df = pd.DataFrame([payload])
        shadow_probability = float(shadow.predict_proba_df(df).iloc[0])
        diff = abs(shadow_probability - primary_probability)
        agree = (shadow_probability >= 0.5) == (primary_probability >= 0.5)
        SHADOW_DIFF.observe(diff)
        SHADOW_PREDICTIONS.labels(agree=str(int(agree))).inc()
        logger.info(
            "shadow_prediction",
            extra={
                "request_id": request_id,
                "primary_version": primary_version,
                "shadow_version": shadow.version,
                "primary_probability": primary_probability,
                "shadow_probability": shadow_probability,
                "abs_diff": diff,
            },
        )
    except Exception as exc:  # noqa: BLE001 - теневой запуск не должен ломать основной ответ
        logger.warning(
            "shadow_prediction_failed", extra={"request_id": request_id, "error": str(exc)}
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Я загружаю основную модель, A/B-модель и shadow-модель один раз при старте."""
    setup_logging(
        level=os.environ.get("LOG_LEVEL"),
        log_file=os.environ.get("LOG_FILE"),
    )
    primary = build_predictor_from_env()
    challenger = _load_optional_predictor(
        "MODEL_B_PATH",
        "MODEL_B_BACKEND",
        "MODEL_B_PREPROCESSOR_PATH",
        "MODEL_B_VERSION",
        "MODEL_B_METADATA_PATH",
    )
    shadow = _load_optional_predictor(
        "SHADOW_MODEL_PATH",
        "SHADOW_MODEL_BACKEND",
        "SHADOW_PREPROCESSOR_PATH",
        "SHADOW_VERSION",
        "SHADOW_METADATA_PATH",
    )
    weight_b = float(os.environ.get("AB_WEIGHT_B", "0.0") or 0.0)
    weight_b = max(0.0, min(1.0, weight_b))

    app.state.primary = primary
    app.state.challenger = challenger
    app.state.shadow = shadow
    app.state.ab_weight_b = weight_b
    set_model_info("A", primary.version, primary.backend)
    if challenger is not None:
        set_model_info("B", challenger.version, challenger.backend)
    logger.info(
        "service_started",
        extra={
            "backend": primary.backend,
            "model_version": primary.version,
            "ab_enabled": challenger is not None and weight_b > 0,
            "shadow_enabled": shadow is not None,
        },
    )
    yield
    logger.info("service_stopped")


app = FastAPI(
    title="Credit Scoring PD Model",
    description="Сервис оценки вероятности дефолта клиентов кредитных карт",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Я измеряю длительность каждого запроса, пишу метрики и JSON-лог."""
    started = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration = time.perf_counter() - started
        path = request.url.path if request.url.path in KNOWN_PATHS else "other"
        observe_request(request.method, path, status_code, duration)
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status": status_code,
                "duration_ms": round(duration * 1000.0, 3),
            },
        )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Я перенаправляю корневой запрос на Swagger-документацию."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health(request: Request) -> dict:
    """Проверка готовности сервиса и наличия загруженной модели в памяти."""
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "primary")}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    """Я возвращаю сведения об основной, A/B и теневой моделях."""
    state = request.app.state
    info = {
        "primary": state.primary.info(),
        "ab_enabled": getattr(state, "challenger", None) is not None
        and float(getattr(state, "ab_weight_b", 0.0)) > 0,
        "ab_weight_b": float(getattr(state, "ab_weight_b", 0.0)),
        "challenger": state.challenger.info() if getattr(state, "challenger", None) else None,
        "shadow_enabled": getattr(state, "shadow", None) is not None,
        "shadow": state.shadow.info() if getattr(state, "shadow", None) else None,
    }
    return info


@app.get("/metrics")
def metrics() -> Response:
    """Я отдаю Prometheus-метрики и подтягиваю актуальный отчёт дрейфа из файла."""
    report_path = os.environ.get("DRIFT_REPORT_PATH") or str(DRIFT_DIR / "latest_summary.json")
    update_drift_metrics_from_file(report_path)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: ClientFeatures,
    response: Response,
    background_tasks: BackgroundTasks,
    request: Request,
    x_ab_variant: str | None = Header(default=None, alias="X-AB-Variant"),
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
) -> dict:
    """Выполняет скоринг одного клиента: возвращает класс дефолта, вероятность и версию."""
    started = time.perf_counter()
    state = request.app.state
    variant, predictor = _choose_variant(state, x_ab_variant, x_client_id)
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    try:
        df = pd.DataFrame([payload.model_dump()])
        probability = float(predictor.predict_proba_df(df).iloc[0])
    except Exception as exc:  # noqa: BLE001 - возвращаю ошибки инференса как HTTP 500
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    duration = time.perf_counter() - started
    prediction = int(probability >= 0.5)
    observed_probability = round(probability, 6)
    observe_prediction(
        variant, predictor.version, prediction, probability, duration, predictor.backend, 1
    )
    response.headers["X-Model-Version"] = predictor.version
    response.headers["X-AB-Variant"] = variant
    logger.info(
        "prediction",
        extra={
            "request_id": request_id,
            "variant": variant,
            "model_version": predictor.version,
            "backend": predictor.backend,
            "default_prediction": prediction,
            "default_probability": observed_probability,
            "duration_ms": round(duration * 1000.0, 3),
        },
    )
    if getattr(state, "shadow", None) is not None:
        background_tasks.add_task(
            _run_shadow,
            state.shadow,
            payload.model_dump(),
            probability,
            predictor.version,
            request_id,
        )
    return {
        "default_prediction": prediction,
        "default_probability": observed_probability,
        "model_version": predictor.version,
        "variant": variant,
    }


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(
    payloads: list[ClientFeatures],
    response: Response,
    request: Request,
    x_ab_variant: str | None = Header(default=None, alias="X-AB-Variant"),
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
) -> list[dict]:
    """Выполняет пакетный скоринг списка клиентов за один запрос."""
    started = time.perf_counter()
    state = request.app.state
    variant, predictor = _choose_variant(state, x_ab_variant, x_client_id)
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    try:
        df = pd.DataFrame([item.model_dump() for item in payloads])
        probabilities = predictor.predict_proba_df(df).to_numpy()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}") from exc

    duration = time.perf_counter() - started
    per_item = duration / max(len(probabilities), 1)
    results = []
    for probability in probabilities:
        probability = float(probability)
        prediction = int(probability >= 0.5)
        observe_prediction(
            variant,
            predictor.version,
            prediction,
            probability,
            per_item,
            predictor.backend,
            len(probabilities),
        )
        results.append(
            {
                "default_prediction": prediction,
                "default_probability": round(probability, 6),
                "model_version": predictor.version,
                "variant": variant,
            }
        )
    response.headers["X-Model-Version"] = predictor.version
    response.headers["X-AB-Variant"] = variant
    logger.info(
        "batch_prediction",
        extra={
            "request_id": request_id,
            "variant": variant,
            "model_version": predictor.version,
            "backend": predictor.backend,
            "batch_size": len(results),
            "duration_ms": round(duration * 1000.0, 3),
        },
    )
    return results
