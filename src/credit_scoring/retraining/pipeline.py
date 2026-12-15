"""Пайплайн переобучения: проверка триггеров, обучение, валидация и promotion."""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from credit_scoring.config import (
    DRIFT_DIR,
    MLFLOW_MODEL_NAME,
    MODEL_FILE,
    NN_DIR,
    NN_METRICS_FILE,
    NN_METADATA_FILE,
    ONNX_DIR,
    PROCESSED_DATA_FILE,
    PROJECT_ROOT,
    RETRAINING_DIR,
)
from credit_scoring.nn.export_onnx import export_model_to_onnx
from credit_scoring.nn.quantize import quantize_and_report
from credit_scoring.nn.train import train_nn_model
from credit_scoring.nn.validate_onnx import validate_onnx_model
from credit_scoring.retraining.promotion import evaluate_candidate
from credit_scoring.retraining.triggers import TriggerConfig, should_retrain


def _load_json(path: Path | str | None) -> dict | None:
    """Я читаю JSON-файл, если он существует, иначе возвращаю None."""
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def _champion_metrics() -> dict:
    """Я загружаю метрики текущей чемпионской модели из NN или sklearn-метрик."""
    for path in (NN_METRICS_FILE, Path(MODEL_FILE).with_name("metrics.json")):
        data = _load_json(path)
        if data:
            return data
    return {}


def _register_mlflow_model(run_id: str | None, version: str) -> dict:
    """Я пытаюсь зарегистрировать обученную модель в MLflow Model Registry."""
    if not run_id:
        return {"registered": False, "reason": "no_mlflow_run_id"}
    try:
        import mlflow

        client = mlflow.tracking.MlflowClient()
        model_uri = f"runs:/{run_id}/pytorch_model"
        model_version = mlflow.register_model(model_uri=model_uri, name=MLFLOW_MODEL_NAME)
        client.set_model_version_tag(
            MLFLOW_MODEL_NAME, model_version.version, "local_version", version
        )
        return {
            "registered": True,
            "name": MLFLOW_MODEL_NAME,
            "version": str(model_version.version),
        }
    except Exception as exc:  # noqa: BLE001 - регистрация в MLflow не должна ломать пайплайн
        return {"registered": False, "reason": str(exc)[:300]}


def _copy_artifacts(candidate_nn: Path, candidate_onnx: Path) -> None:
    """Я копирую артефакты кандидата в каталоги продакшн-модели после успешного promotion."""
    NN_DIR.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "preprocessor.joblib", "metrics.json", "metadata.json"):
        shutil.copy2(candidate_nn / name, NN_DIR / name)
    for name in (
        "nn_model.onnx",
        "nn_model_int8.onnx",
        "validation_report.json",
        "quantization_report.json",
        "onnx_metadata.json",
    ):
        source = candidate_onnx / name
        if source.exists():
            shutil.copy2(source, ONNX_DIR / name)


def run_retraining_pipeline(
    data_path: Path | str = PROCESSED_DATA_FILE,
    drift_report_path: Path | str | None = None,
    performance_report_path: Path | str | None = None,
    new_rows: int = 0,
    force: bool = False,
    epochs: int = 8,
    output_dir: Path | str = RETRAINING_DIR,
    candidate_root: Path | str = "models/candidate",
    trigger_config: TriggerConfig | None = None,
    device: str | None = None,
) -> dict:
    """Я выполняю полный цикл переобучения и записываю отчёт о решении."""
    drift_report = _load_json(drift_report_path or (DRIFT_DIR / "latest_summary.json"))
    performance_report = _load_json(
        performance_report_path or (DRIFT_DIR / "performance_decay_report.json")
    )
    trigger = should_retrain(
        drift_report=drift_report,
        performance_report=performance_report,
        new_rows=new_rows,
        force=force,
        config=trigger_config,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "retrain_report.json"
    timestamp = datetime.now(timezone.utc).isoformat()

    if not trigger["should_retrain"]:
        report = {
            "timestamp": timestamp,
            "action": "skipped",
            "trigger": trigger,
            "promotion": None,
        }
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)
        return report

    candidate_root = Path(candidate_root)
    if not candidate_root.is_absolute():
        candidate_root = PROJECT_ROOT / candidate_root
    candidate_nn = candidate_root / "nn"
    candidate_onnx = candidate_root / "onnx"
    candidate_nn.mkdir(parents=True, exist_ok=True)
    candidate_onnx.mkdir(parents=True, exist_ok=True)

    version = f"nn-candidate-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    df = pd.read_csv(data_path)
    train_result = train_nn_model(
        df,
        epochs=epochs,
        output_dir=candidate_nn,
        version=version,
        device=device,
        log_to_mlflow=True,
    )
    export_info = export_model_to_onnx(candidate_nn / "model.pt", candidate_onnx / "nn_model.onnx")
    validate_onnx_model(
        model_path=candidate_nn / "model.pt",
        onnx_path=candidate_onnx / "nn_model.onnx",
        preprocessor_path=candidate_nn / "preprocessor.joblib",
        data_path=data_path,
        report_path=candidate_onnx / "validation_report.json",
    )
    quantization = quantize_and_report(
        fp32_path=candidate_onnx / "nn_model.onnx",
        quantized_path=candidate_onnx / "nn_model_int8.onnx",
        report_path=candidate_onnx / "quantization_report.json",
        preprocessor_path=candidate_nn / "preprocessor.joblib",
        data_path=data_path,
    )
    candidate_metrics = quantization.get("metrics_int8") or train_result["metrics"]
    champion_metrics = _champion_metrics()
    promotion = evaluate_candidate(champion_metrics, candidate_metrics)
    mlflow_registry = {"registered": False, "reason": "not_promoted"}

    if promotion["promote"]:
        _copy_artifacts(candidate_nn, candidate_onnx)
        metadata = _load_json(NN_METADATA_FILE) or {}
        metadata.update(
            {
                "promoted": True,
                "promoted_at": timestamp,
                "previous_champion_metrics": champion_metrics,
                "candidate_metrics": candidate_metrics,
                "onnx_export": export_info,
            }
        )
        with open(NN_METADATA_FILE, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)
        mlflow_registry = _register_mlflow_model(train_result.get("run_id"), version)
        action = "promoted"
    else:
        action = "rejected"

    report = {
        "timestamp": timestamp,
        "action": action,
        "trigger": trigger,
        "version": version,
        "candidate_metrics": candidate_metrics,
        "candidate_pytorch_metrics": train_result["metrics"],
        "champion_metrics": champion_metrics,
        "promotion": promotion,
        "onnx_validation": _load_json(candidate_onnx / "validation_report.json"),
        "quantization": quantization,
        "mlflow_registry": mlflow_registry,
        "candidate_dir": str(candidate_root),
    }
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, default=str)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE))
    parser.add_argument("--drift-report", default=None)
    parser.add_argument("--performance-report", default=None)
    parser.add_argument("--new-rows", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output-dir", default=str(RETRAINING_DIR))
    parser.add_argument("--candidate-root", default="models/candidate")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    report = run_retraining_pipeline(
        data_path=args.data,
        drift_report_path=args.drift_report,
        performance_report_path=args.performance_report,
        new_rows=args.new_rows,
        force=args.force,
        epochs=args.epochs,
        output_dir=args.output_dir,
        candidate_root=args.candidate_root,
        device=args.device,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    sys.exit(main())
