"""Мониторинг дрифта данных через Evidently AI с выгрузкой HTML и JSON отчётов."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from credit_scoring.config import (
    DRIFT_DIR,
    NN_PREPROCESSOR_FILE,
    ONNX_QUANTIZED_MODEL_FILE,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from credit_scoring.features.build_features import build_features
from credit_scoring.models.train import split_data

MONITORED_FEATURES = ["LIMIT_BAL", "AGE", "PAY_0", "UTILIZATION_mean", "DELINQUENCY_COUNT"]
EPSILON = 1e-6


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Я рассчитываю PSI между эталонным и новым распределением по квантильным корзинам."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        quantiles = np.linspace(expected.min() - 1, expected.max() + 1, bins + 1)
    quantiles[0], quantiles[-1] = -np.inf, np.inf
    expected_counts = np.histogram(expected, bins=quantiles)[0] / max(len(expected), 1)
    actual_counts = np.histogram(actual, bins=quantiles)[0] / max(len(actual), 1)
    expected_counts = np.clip(expected_counts, EPSILON, None)
    actual_counts = np.clip(actual_counts, EPSILON, None)
    return float(
        np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    )


def _deep_find(obj, keys: set[str]):
    """Я рекурсивно ищу ключи из множества в словаре Evidently."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in keys and not isinstance(value, (dict, list)):
                return value
        for value in obj.values():
            found = _deep_find(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _deep_find(item, keys)
            if found is not None:
                return found
    return None


def _deep_find_list(obj, key_name: str) -> list | None:
    """Я рекурсивно ищу список по заданному имени ключа в словаре Evidently."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == key_name and isinstance(value, list):
                return value
        for value in obj.values():
            found = _deep_find_list(value, key_name)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _deep_find_list(item, key_name)
            if found is not None:
                return found
    return None


def _extract_evidently_summary(result_dict: dict) -> dict:
    """Я вытаскиваю из полного отчёта Evidently долю и список дрифтующих признаков."""
    share = _deep_find(result_dict, {"share_of_drifted_columns"})
    dataset_drift = _deep_find(result_dict, {"dataset_drift"})
    drifted_columns = _deep_find_list(result_dict, "drifted_columns")
    if drifted_columns is None:
        drifted_columns = _deep_find(result_dict, {"drifted_columns"}) or []
    if isinstance(drifted_columns, list):
        drifted = [str(item) for item in drifted_columns]
    else:
        drifted = []
    try:
        drift_share = float(share) if share is not None else None
    except (TypeError, ValueError):
        drift_share = None
    if drift_share is None and drifted:
        drift_share = len(drifted) / max(len(drifted) + 1, 1)
    if drift_share is None:
        drift_share = 0.0
    if dataset_drift is None:
        dataset_drift = False
    return {
        "dataset_drift": bool(dataset_drift),
        "share_of_drifted_columns": round(float(drift_share), 4),
        "drifted_columns": drifted,
    }


def _compute_feature_psi(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Я считаю PSI по ключевым исходным и сконструированным признакам."""
    reference_featured = build_features(reference)
    current_featured = build_features(current)
    psi: dict[str, float] = {}
    for name in MONITORED_FEATURES:
        if name in reference_featured.columns and name in current_featured.columns:
            try:
                psi[name] = round(
                    population_stability_index(
                        reference_featured[name].to_numpy(),
                        current_featured[name].to_numpy(),
                    ),
                    4,
                )
            except (TypeError, ValueError):
                continue
    return psi


def _compute_score_psi(reference: pd.DataFrame, current: pd.DataFrame) -> float | None:
    """Я считаю PSI вероятностей дефолта, если артефакты ONNX-модели существуют."""
    try:
        from credit_scoring.api.inference import OnnxPredictor

        if not (ONNX_QUANTIZED_MODEL_FILE.exists() and NN_PREPROCESSOR_FILE.exists()):
            return None
        predictor = OnnxPredictor(ONNX_QUANTIZED_MODEL_FILE, NN_PREPROCESSOR_FILE)
        ref_probs = predictor.predict_proba_df(
            reference.drop(columns=[TARGET_COLUMN], errors="ignore")
        )
        cur_probs = predictor.predict_proba_df(
            current.drop(columns=[TARGET_COLUMN], errors="ignore")
        )
        return round(population_stability_index(ref_probs.to_numpy(), cur_probs.to_numpy()), 4)
    except Exception:  # noqa: BLE001 - расчёт PSI скора не должен ломать отчёт Evidently
        return None


def run_evidently_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target: str | None = TARGET_COLUMN,
    output_dir: Path | str = DRIFT_DIR,
    drift_share_threshold: float = 0.3,
    psi_threshold: float = 0.25,
) -> dict:
    """Я запускаю Evidently Report, сохраняю HTML/JSON и возвращаю сводку дрифта."""
    # В pandas 3.1 убрали внутреннюю функцию infer_dtype_from_object, которую
    # импортирует legacy-часть Evidently. Я добавляю совместимую заглушку до импорта.
    import pandas.core.dtypes.common as pandas_dtypes

    if not hasattr(pandas_dtypes, "infer_dtype_from_object"):
        pandas_dtypes.infer_dtype_from_object = lambda value: value  # type: ignore[attr-defined]

    from evidently import Report
    from evidently.presets import DataDriftPreset

    try:
        from evidently.presets import DataSummaryPreset as QualityPreset
    except ImportError:  # noqa: F401
        QualityPreset = None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = [DataDriftPreset()]
    if QualityPreset is not None:
        metrics.append(QualityPreset())
    report = Report(metrics=metrics)
    snapshot = report.run(reference_data=reference, current_data=current)
    html_path = output_dir / "evidently_report.html"
    json_path = output_dir / "evidently_report.json"
    snapshot.save_html(str(html_path))
    result_dict = snapshot.dict()
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result_dict, file, indent=2, ensure_ascii=False, default=str)

    evidently_summary = _extract_evidently_summary(result_dict)
    feature_psi = _compute_feature_psi(reference, current)
    score_psi = _compute_score_psi(reference, current)
    max_feature_psi = max(feature_psi.values()) if feature_psi else 0.0
    psi_drift = max_feature_psi >= psi_threshold or (
        score_psi is not None and score_psi >= psi_threshold
    )
    drift_detected = bool(
        evidently_summary["dataset_drift"]
        or evidently_summary["share_of_drifted_columns"] >= drift_share_threshold
        or psi_drift
    )
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "drift_detected": drift_detected,
        **evidently_summary,
        "feature_psi": feature_psi,
        "score_psi": score_psi,
        "thresholds": {
            "drift_share": drift_share_threshold,
            "psi": psi_threshold,
        },
        "html_report": str(html_path),
        "json_report": str(json_path),
        "verdict": "SIGNIFICANT drift" if drift_detected else "OK (no significant drift)",
    }
    summary_path = output_dir / "latest_summary.json"
    existing = {}
    if summary_path.exists():
        try:
            with open(summary_path, encoding="utf-8") as file:
                existing = json.load(file)
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.update(summary)
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2, ensure_ascii=False, default=str)
    return summary


def prepare_train_test_frames(
    data_path: Path | str = PROCESSED_DATA_FILE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Я делю очищенный датасет на эталонную (train) и текущую (test) выборки."""
    df = pd.read_csv(data_path)
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=test_size, random_state=random_state
    )
    reference = df.loc[X_train.index]
    current = df.loc[X_test.index]
    return reference.reset_index(drop=True), current.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE), help="Очищенный CSV датасета")
    parser.add_argument("--current", default=None, help="Отдельный CSV для текущих данных")
    parser.add_argument("--output-dir", default=str(DRIFT_DIR))
    parser.add_argument("--drift-share-threshold", type=float, default=0.3)
    parser.add_argument("--psi-threshold", type=float, default=0.25)
    parser.add_argument(
        "--fail-on-drift", action="store_true", help="Код выхода 1 при обнаружении дрифта"
    )
    args = parser.parse_args(argv)

    reference, test_frame = prepare_train_test_frames(args.data)
    if args.current:
        current = pd.read_csv(args.current)
    else:
        current = test_frame
    summary = run_evidently_report(
        reference,
        current,
        output_dir=args.output_dir,
        drift_share_threshold=args.drift_share_threshold,
        psi_threshold=args.psi_threshold,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    if args.fail_on_drift and summary["drift_detected"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
