"""Prometheus-метрики для REST API и модель-ориентированных показателей."""

import json
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "credit_scoring_http_requests",
    "Количество HTTP-запросов к сервису",
    ["method", "path", "status"],
)
REQUEST_LATENCY = Histogram(
    "credit_scoring_http_request_duration_seconds",
    "Длительность обработки HTTP-запроса в секундах",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PREDICTION_COUNT = Counter(
    "credit_scoring_predictions",
    "Количество предсказаний модели",
    ["variant", "model_version", "prediction"],
)
INFERENCE_LATENCY = Histogram(
    "credit_scoring_inference_duration_seconds",
    "Длительность инференса модели в секундах",
    ["backend", "model_version", "batch_bucket"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTION_PROBABILITY = Histogram(
    "credit_scoring_default_probability",
    "Распределение вероятностей дефолта, выданных моделью",
    ["variant", "model_version"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MODEL_INFO = Gauge(
    "credit_scoring_model_info",
    "Информация о загруженной версии модели (всегда 1)",
    ["variant", "model_version", "backend"],
)
AB_REQUESTS = Counter(
    "credit_scoring_ab_requests",
    "Количество запросов по вариантам A/B-тестирования",
    ["variant", "model_version"],
)
SHADOW_DIFF = Histogram(
    "credit_scoring_shadow_probability_diff",
    "Абсолютная разница вероятностей основного и теневого предикторов",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0),
)
SHADOW_PREDICTIONS = Counter(
    "credit_scoring_shadow_predictions",
    "Количество теневых предсказаний",
    ["agree"],
)
DRIFT_PSI = Gauge(
    "credit_scoring_drift_psi",
    "Значение PSI по признаку или скору",
    ["feature"],
)
DRIFT_DETECTED = Gauge(
    "credit_scoring_drift_detected",
    "Флаг обнаружения дрифта или деградации качества",
    ["metric"],
)
MODEL_PERFORMANCE = Gauge(
    "credit_scoring_model_performance",
    "Метрика качества модели на отложенных метках",
    ["metric"],
)


def batch_bucket(batch_size: int) -> str:
    """Я возвращаю метку корзины размера батча, чтобы не плодить кардинальность."""
    if batch_size <= 1:
        return "1"
    if batch_size <= 16:
        return "2-16"
    if batch_size <= 64:
        return "17-64"
    return "65+"


def observe_request(method: str, path: str, status: int, duration: float) -> None:
    """Я обновляю счётчики и гистограмму HTTP-запросов."""
    REQUEST_COUNT.labels(method=method, path=path, status=str(status)).inc()
    REQUEST_LATENCY.labels(method=method, path=path).observe(duration)


def observe_prediction(
    variant: str,
    model_version: str,
    prediction: int,
    probability: float,
    duration: float,
    backend: str,
    batch_size: int,
) -> None:
    """Я обновляю метрики предсказаний, задержки и распределения вероятностей."""
    PREDICTION_COUNT.labels(
        variant=variant, model_version=model_version, prediction=str(prediction)
    ).inc()
    INFERENCE_LATENCY.labels(
        backend=backend, model_version=model_version, batch_bucket=batch_bucket(batch_size)
    ).observe(duration)
    PREDICTION_PROBABILITY.labels(variant=variant, model_version=model_version).observe(
        max(0.0, min(1.0, float(probability)))
    )
    AB_REQUESTS.labels(variant=variant, model_version=model_version).inc()


def set_model_info(variant: str, model_version: str, backend: str) -> None:
    """Я выставляю единичную метку текущей версии модели для алертов и дашбордов."""
    MODEL_INFO.labels(variant=variant, model_version=model_version, backend=backend).set(1)


def update_drift_metrics_from_file(report_path: Path | str | None) -> None:
    """Я подтягиваю значения дрифта и качества из JSON-отчёта в Prometheus-метрики."""
    if not report_path:
        return
    path = Path(report_path)
    if not path.exists():
        return
    try:
        with open(path, encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError):
        return

    feature_psi = report.get("feature_psi") or {}
    score_psi = report.get("score_psi")
    if score_psi is not None:
        DRIFT_PSI.labels(feature="score").set(float(score_psi))
    for feature, value in feature_psi.items():
        try:
            DRIFT_PSI.labels(feature=str(feature)).set(float(value))
        except (TypeError, ValueError):
            continue
    if "drift_detected" in report:
        DRIFT_DETECTED.labels(metric="dataset_drift").set(1.0 if report["drift_detected"] else 0.0)
    if "performance_decay" in report:
        DRIFT_DETECTED.labels(metric="performance_decay").set(
            1.0 if report["performance_decay"] else 0.0
        )
    for metric_name, value in (report.get("metrics") or {}).items():
        try:
            MODEL_PERFORMANCE.labels(metric=str(metric_name)).set(float(value))
        except (TypeError, ValueError):
            continue
