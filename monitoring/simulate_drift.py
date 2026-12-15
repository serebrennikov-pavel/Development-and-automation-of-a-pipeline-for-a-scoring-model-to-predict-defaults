"""Симуляция продакшн-трафика и мониторинг дрейфа данных/предсказаний с помощью PSI.

Батчи «новых» клиентов сэмплируются из отложенной тестовой выборки и оцениваются
моделью (через запущенный FastAPI-сервис или напрямую локальным пайплайном).
Индекс стабильности популяции (Population Stability Index, PSI) вычисляется для
распределения вероятностей дефолта и ключевых признаков относительно обучающей выборки:

    PSI < 0.10        -> существенного дрейфа нет
    0.10 <= PSI < 0.25 -> умеренный дрейф (требуется наблюдение)
    PSI >= 0.25       -> существенный дрейф (рекомендуется переобучение модели)

Использование:
    python monitoring/simulate_drift.py [--api-url URL] [--batches 5]
                                        [--batch-size 500] [--inject-drift]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_scoring.config import (  # noqa: E402
    MODEL_FILE,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from credit_scoring.models.predict import load_model, predict_proba_df  # noqa: E402
from credit_scoring.models.train import split_data  # noqa: E402

PSI_BINS = 10
EPSILON = 1e-6

# Признаки, отслеживаемые задачей мониторинга (сконструированные и исходные).
MONITORED_FEATURES = ["LIMIT_BAL", "AGE", "PAY_0", "UTILIZATION_mean", "DELINQUENCY_COUNT"]


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, bins: int = PSI_BINS
) -> float:
    """Рассчитывает индекс PSI между эталонной (expected) и новой (actual) выборками."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:  # если эталон почти константный - равномерная сетка корзин
        quantiles = np.linspace(expected.min() - 1, expected.max() + 1, bins + 1)
    quantiles[0], quantiles[-1] = -np.inf, np.inf
    expected_counts = np.histogram(expected, bins=quantiles)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=quantiles)[0] / max(len(actual), 1)
    expected_counts = np.clip(expected_counts, EPSILON, None)
    actual_counts = np.clip(actual_counts, EPSILON, None)
    return float(
        np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    )


def classify_psi(value: float) -> str:
    """Сопоставляет численное значение PSI с текстовым вердиктом о наличии дрейфа."""
    if value < 0.1:
        return "OK (no significant drift)"
    if value < 0.25:
        return "MODERATE drift"
    return "SIGNIFICANT drift"


def inject_drift(batch: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Искусственно сдвигает ключевые признаки для демонстрации обнаружения дрейфа."""
    drifted = batch.copy()
    drifted["LIMIT_BAL"] = (drifted["LIMIT_BAL"] * 1.5).round(0)
    drifted["AGE"] = drifted["AGE"] + 10
    drifted["PAY_0"] = drifted["PAY_0"] + 2
    return drifted


def score_batch(api_url: str | None, model, batch: pd.DataFrame) -> np.ndarray:
    """Оценивает батч клиентов через HTTP API (если задан URL) либо локальной моделью."""
    if api_url:
        response = requests.post(
            f"{api_url.rstrip('/')}/predict/batch",
            json=batch.to_dict(orient="records"),
            timeout=120,
        )
        response.raise_for_status()
        return np.array([item["default_probability"] for item in response.json()])
    return predict_proba_df(model, batch).to_numpy()


def run_monitoring(
    api_url: str | None = None,
    n_batches: int = 5,
    batch_size: int = 500,
    inject: bool = False,
    output_path: Path | str = REPORTS_DIR / "drift_report.json",
) -> dict:
    """Симулирует поток данных, рассчитывает PSI по скору и признакам и сохраняет отчёт."""
    from credit_scoring.features.build_features import build_features

    df = pd.read_csv(PROCESSED_DATA_FILE)
    X_train, X_test, _, _ = split_data(df, TEST_SIZE, RANDOM_STATE)
    raw_reference = df.loc[X_train.index]
    raw_pool = df.loc[X_test.index].drop(columns=[TARGET_COLUMN])

    reference_featured = build_features(raw_reference)
    reference_score = None
    model = None
    if not api_url:
        model = load_model(MODEL_FILE)
        reference_score = predict_proba_df(model, raw_reference).to_numpy()
    else:
        reference_sample = raw_reference.sample(
            n=min(2000, len(raw_reference)), random_state=RANDOM_STATE
        )
        reference_score = score_batch(api_url, None, reference_sample)

    rng = np.random.default_rng(RANDOM_STATE)
    report = {
        "api_url": api_url,
        "n_batches": n_batches,
        "batch_size": batch_size,
        "drift_injected": inject,
        "batches": [],
    }

    for batch_idx in range(n_batches):
        rows = rng.choice(len(raw_pool), size=min(batch_size, len(raw_pool)), replace=False)
        batch = raw_pool.iloc[rows].reset_index(drop=True)
        if inject:
            batch = inject_drift(batch)

        scores = score_batch(api_url, model, batch)

        batch_featured = build_features(batch)
        psi_scores = population_stability_index(reference_score, scores)
        feature_psi = {
            name: population_stability_index(reference_featured[name], batch_featured[name])
            for name in MONITORED_FEATURES
        }
        entry = {
            "batch": batch_idx + 1,
            "n_clients": len(batch),
            "mean_default_probability": round(float(scores.mean()), 4),
            "score_psi": round(psi_scores, 4),
            "verdict": classify_psi(psi_scores),
            "feature_psi": {k: round(v, 4) for k, v in feature_psi.items()},
        }
        report["batches"].append(entry)
        print(
            f"batch {entry['batch']}: score PSI={entry['score_psi']:.4f} "
            f"({entry['verdict']}), mean PD={entry['mean_default_probability']:.4f}"
        )
        for name, value in feature_psi.items():
            print(f"    {name:<20} PSI={value:.4f}  {classify_psi(value)}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"\nDrift report saved to {output_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=None, help="Например, http://localhost:8000")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--inject-drift",
        action="store_true",
        help="Искусственно сдвинуть признаки для демонстрации обнаружения дрейфа",
    )
    args = parser.parse_args(argv)
    run_monitoring(args.api_url, args.batches, args.batch_size, args.inject_drift)


if __name__ == "__main__":
    main()
