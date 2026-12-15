"""Валидация корректности конвертации нейросети PyTorch -> ONNX."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from credit_scoring.config import (
    NN_MODEL_FILE,
    NN_PREPROCESSOR_FILE,
    ONNX_MODEL_FILE,
    ONNX_VALIDATION_REPORT,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
)
from credit_scoring.features.build_features import MODEL_FEATURES
from credit_scoring.models.metrics import compute_metrics
from credit_scoring.models.train import split_data
from credit_scoring.nn.model import load_nn_checkpoint


def _to_dense(preprocessor, features: pd.DataFrame) -> np.ndarray:
    """Я преобразую признаки в плотную матрицу float32 для инференса."""
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=np.float32)


def _predict_pytorch(model, features: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Я считаю вероятности дефолта исходной PyTorch-моделью."""
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        output = model(tensor).detach().cpu().numpy().reshape(-1)
    return np.asarray(output, dtype=np.float64)


def _predict_onnx(session, features: np.ndarray) -> np.ndarray:
    """Я считаю вероятности дефолта через ONNX Runtime."""
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: features.astype(np.float32)})[0]
    return np.asarray(output, dtype=np.float64).reshape(-1)


def validate_onnx_model(
    model_path: Path | str = NN_MODEL_FILE,
    onnx_path: Path | str = ONNX_MODEL_FILE,
    preprocessor_path: Path | str = NN_PREPROCESSOR_FILE,
    data_path: Path | str = PROCESSED_DATA_FILE,
    report_path: Path | str = ONNX_VALIDATION_REPORT,
    tolerance: float = 1e-4,
    auc_tolerance: float = 0.01,
) -> dict:
    """Я сравниваю выходы PyTorch и ONNX на тестовой выборке и пишу отчёт."""
    import onnxruntime as ort

    model = load_nn_checkpoint(model_path, device="cpu")
    preprocessor = joblib.load(preprocessor_path)
    df = pd.read_csv(data_path)
    _, X_test_raw, _, y_test = split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_test = _to_dense(preprocessor, X_test_raw[MODEL_FEATURES])
    y_test_np = y_test.to_numpy()

    torch_probs = _predict_pytorch(model, X_test)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_probs = _predict_onnx(session, X_test)

    diff = np.abs(torch_probs - onnx_probs)
    max_abs_diff = float(diff.max()) if len(diff) else 0.0
    mean_abs_diff = float(diff.mean()) if len(diff) else 0.0
    class_agreement = float(
        np.mean((torch_probs >= 0.5) == (onnx_probs >= 0.5)) if len(torch_probs) else 1.0
    )

    class_torch_metrics = compute_metrics(y_test_np, torch_probs)
    class_onnx_metrics = compute_metrics(y_test_np, onnx_probs)
    auc_diff = float(abs(class_torch_metrics["roc_auc"] - class_onnx_metrics["roc_auc"]))

    batch_checks = {}
    for size in (1, 7, 64):
        subset = X_test[:size]
        torch_part = _predict_pytorch(model, subset)
        onnx_part = _predict_onnx(session, subset)
        batch_checks[f"batch_{size}"] = float(np.abs(torch_part - onnx_part).max())

    passed = bool(
        max_abs_diff <= tolerance
        and auc_diff <= auc_tolerance
        and class_agreement >= 0.99
        and all(value <= tolerance for value in batch_checks.values())
    )
    report = {
        "onnx_path": str(onnx_path),
        "model_path": str(model_path),
        "n_samples": int(len(y_test_np)),
        "input_dim": int(X_test.shape[1]),
        "tolerance": tolerance,
        "auc_tolerance": auc_tolerance,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "class_agreement": class_agreement,
        "auc_diff": auc_diff,
        "pytorch_metrics": class_torch_metrics,
        "onnx_metrics": class_onnx_metrics,
        "dynamic_batch_checks": batch_checks,
        "passed": passed,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(NN_MODEL_FILE))
    parser.add_argument("--onnx", default=str(ONNX_MODEL_FILE))
    parser.add_argument("--preprocessor", default=str(NN_PREPROCESSOR_FILE))
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE))
    parser.add_argument("--report", default=str(ONNX_VALIDATION_REPORT))
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args(argv)
    report = validate_onnx_model(
        model_path=args.model,
        onnx_path=args.onnx,
        preprocessor_path=args.preprocessor,
        data_path=args.data,
        report_path=args.report,
        tolerance=args.tolerance,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    sys.exit(main())
