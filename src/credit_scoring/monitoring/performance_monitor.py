"""Мониторинг ухудшения качества модели (performance decay) на отложенных метках."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from credit_scoring.config import (
    DRIFT_DIR,
    NN_METRICS_FILE,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from credit_scoring.models.metrics import compute_metrics
from credit_scoring.models.train import split_data


def detect_performance_decay(
    baseline_metrics: dict,
    current_metrics: dict,
    auc_drop_threshold: float = 0.05,
    f1_drop_threshold: float = 0.05,
) -> dict:
    """Я сравниваю метрики с базовыми и возвращаю вердикт о деградации качества."""
    baseline_auc = float(baseline_metrics.get("roc_auc", 0.0))
    current_auc = float(current_metrics.get("roc_auc", 0.0))
    baseline_f1 = float(baseline_metrics.get("f1", 0.0))
    current_f1 = float(current_metrics.get("f1", 0.0))
    auc_drop = baseline_auc - current_auc
    f1_drop = baseline_f1 - current_f1
    reasons = []
    if auc_drop > auc_drop_threshold:
        reasons.append(f"roc_auc dropped by {auc_drop:.4f}")
    if f1_drop > f1_drop_threshold:
        reasons.append(f"f1 dropped by {f1_drop:.4f}")
    return {
        "performance_decay": bool(reasons),
        "auc_drop": round(auc_drop, 6),
        "f1_drop": round(f1_drop, 6),
        "reasons": reasons,
        "thresholds": {
            "auc_drop": auc_drop_threshold,
            "f1_drop": f1_drop_threshold,
        },
    }


def _apply_shift(batch: pd.DataFrame) -> pd.DataFrame:
    """Я искусственно сдвигаю ключевые признаки для демонстрации деградации качества."""
    shifted = batch.copy()
    shifted["LIMIT_BAL"] = (shifted["LIMIT_BAL"] * 1.5).round(0)
    shifted["AGE"] = shifted["AGE"] + 10
    shifted["PAY_0"] = shifted["PAY_0"] + 2
    return shifted


def evaluate_performance(
    predictor,
    data_path: Path | str = PROCESSED_DATA_FILE,
    baseline_metrics: dict | None = None,
    baseline_path: Path | str | None = NN_METRICS_FILE,
    n_batches: int = 5,
    batch_size: int = 500,
    inject_drift: bool = False,
    auc_drop_threshold: float = 0.05,
    f1_drop_threshold: float = 0.05,
    output_dir: Path | str = DRIFT_DIR,
) -> dict:
    """Я оцениваю метрики модели по батчам с отложенными метками и пишу отчёт."""
    if baseline_metrics is None:
        baseline_metrics = {}
        if baseline_path and Path(baseline_path).exists():
            with open(baseline_path, encoding="utf-8") as file:
                baseline_metrics = json.load(file)
    if not baseline_metrics:
        baseline_metrics = {"roc_auc": 0.75, "f1": 0.5}

    df = pd.read_csv(data_path)
    _, X_test_raw, _, y_test = split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    raw_test = df.loc[X_test_raw.index].reset_index(drop=True)
    labels = y_test.reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_STATE)
    order = rng.permutation(len(raw_test))
    raw_test = raw_test.iloc[order].reset_index(drop=True)
    labels = labels.iloc[order].reset_index(drop=True)

    batch_reports = []
    all_probs = []
    all_true = []
    for batch_index in range(n_batches):
        start = batch_index * batch_size
        end = min(start + batch_size, len(raw_test))
        if start >= len(raw_test):
            break
        batch = raw_test.iloc[start:end].drop(columns=[TARGET_COLUMN], errors="ignore").copy()
        y_batch = labels.iloc[start:end].to_numpy()
        if inject_drift:
            batch = _apply_shift(batch)
        probs = predictor.predict_proba_df(batch).to_numpy()
        all_probs.extend(probs.tolist())
        all_true.extend(y_batch.tolist())
        metrics = compute_metrics(y_batch, probs)
        batch_reports.append(
            {
                "batch": batch_index + 1,
                "n_samples": int(len(batch)),
                "mean_probability": round(float(probs.mean()), 4),
                "metrics": {key: round(value, 6) for key, value in metrics.items()},
            }
        )

    current_metrics = compute_metrics(np.asarray(all_true), np.asarray(all_probs))
    decay = detect_performance_decay(
        baseline_metrics,
        current_metrics,
        auc_drop_threshold=auc_drop_threshold,
        f1_drop_threshold=f1_drop_threshold,
    )
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "inject_drift": bool(inject_drift),
        "n_batches": len(batch_reports),
        "baseline_metrics": baseline_metrics,
        "current_metrics": {key: round(value, 6) for key, value in current_metrics.items()},
        "batches": batch_reports,
        **decay,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "performance_decay_report.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    latest_path = output_dir / "latest_summary.json"
    existing = {}
    if latest_path.exists():
        try:
            with open(latest_path, encoding="utf-8") as file:
                existing = json.load(file)
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.update(
        {
            "performance_decay": decay["performance_decay"],
            "performance_current_metrics": report["current_metrics"],
            "performance_baseline_metrics": baseline_metrics,
            "metrics": report["current_metrics"],
        }
    )
    with open(latest_path, "w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2, ensure_ascii=False, default=str)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE))
    parser.add_argument("--output-dir", default=str(DRIFT_DIR))
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--inject-drift", action="store_true")
    parser.add_argument("--auc-drop-threshold", type=float, default=0.05)
    parser.add_argument("--fail-on-decay", action="store_true")
    args = parser.parse_args(argv)

    from credit_scoring.api.inference import build_predictor_from_env

    predictor = build_predictor_from_env()
    report = evaluate_performance(
        predictor,
        data_path=args.data,
        n_batches=args.batches,
        batch_size=args.batch_size,
        inject_drift=args.inject_drift,
        auc_drop_threshold=args.auc_drop_threshold,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.fail_on_decay and report["performance_decay"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
