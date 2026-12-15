"""Динамическая квантизация ONNX-модели и сравнение метрик до и после оптимизации."""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_scoring.config import (
    NN_PREPROCESSOR_FILE,
    ONNX_MODEL_FILE,
    ONNX_QUANTIZATION_REPORT,
    ONNX_QUANTIZED_MODEL_FILE,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
)
from credit_scoring.features.build_features import MODEL_FEATURES
from credit_scoring.models.metrics import compute_metrics
from credit_scoring.models.train import split_data


def _to_dense(preprocessor, features: pd.DataFrame) -> np.ndarray:
    """Я преобразую признаки в плотную матрицу float32 для инференса."""
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=np.float32)


def quantize_onnx_model(
    input_path: Path | str = ONNX_MODEL_FILE,
    output_path: Path | str = ONNX_QUANTIZED_MODEL_FILE,
) -> Path:
    """Я применяю динамическую квантизацию весов MatMul/Linear к INT8/uint8."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    import onnx

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_proto = onnx.load(str(input_path))
    try:
        quantize_dynamic(
            model_input=model_proto,
            model_output=str(output_path),
            weight_type=QuantType.QUInt8,
        )
    except Exception:
        quantize_dynamic(
            model_input=model_proto,
            model_output=str(output_path),
            weight_type=QuantType.QInt8,
        )
    return output_path


def _measure_latency(session, features: np.ndarray, warmup: int = 5, repeats: int = 20) -> float:
    """Я измеряю среднюю задержку инференса батча в миллисекундах."""
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: features})
    started = time.perf_counter()
    for _ in range(repeats):
        session.run(None, {input_name: features})
    return (time.perf_counter() - started) * 1000.0 / repeats


def quantize_and_report(
    fp32_path: Path | str = ONNX_MODEL_FILE,
    quantized_path: Path | str = ONNX_QUANTIZED_MODEL_FILE,
    report_path: Path | str = ONNX_QUANTIZATION_REPORT,
    preprocessor_path: Path | str = NN_PREPROCESSOR_FILE,
    data_path: Path | str = PROCESSED_DATA_FILE,
    max_auc_drop: float = 0.01,
) -> dict:
    """Я квантизую модель, сравниваю размеры, задержку и метрики и сохраняю отчёт."""
    import onnxruntime as ort

    quantized_path = quantize_onnx_model(fp32_path, quantized_path)
    preprocessor = joblib.load(preprocessor_path)
    df = pd.read_csv(data_path)
    _, X_test_raw, _, y_test = split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_test = _to_dense(preprocessor, X_test_raw[MODEL_FEATURES])
    y_test_np = y_test.to_numpy()

    session_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    session_int8 = ort.InferenceSession(str(quantized_path), providers=["CPUExecutionProvider"])
    input_name = session_fp32.get_inputs()[0].name
    probs_fp32 = np.asarray(
        session_fp32.run(None, {input_name: X_test})[0], dtype=np.float64
    ).reshape(-1)
    probs_int8 = np.asarray(
        session_int8.run(None, {input_name: X_test})[0], dtype=np.float64
    ).reshape(-1)

    metrics_fp32 = compute_metrics(y_test_np, probs_fp32)
    metrics_int8 = compute_metrics(y_test_np, probs_int8)
    auc_drop = float(metrics_fp32["roc_auc"] - metrics_int8["roc_auc"])
    max_abs_diff = float(np.abs(probs_fp32 - probs_int8).max())
    class_agreement = float(np.mean((probs_fp32 >= 0.5) == (probs_int8 >= 0.5)))

    batch_sample = X_test[:64]
    latency_fp32 = _measure_latency(session_fp32, batch_sample)
    latency_int8 = _measure_latency(session_int8, batch_sample)

    size_fp32 = Path(fp32_path).stat().st_size
    size_int8 = quantized_path.stat().st_size
    reduction = 1.0 - size_int8 / max(size_fp32, 1)

    report = {
        "fp32_path": str(fp32_path),
        "quantized_path": str(quantized_path),
        "fp32_size_bytes": size_fp32,
        "quantized_size_bytes": size_int8,
        "size_reduction_percent": round(reduction * 100.0, 2),
        "latency_ms_batch64_fp32": round(latency_fp32, 3),
        "latency_ms_batch64_int8": round(latency_int8, 3),
        "speedup_batch64": round(latency_fp32 / max(latency_int8, 1e-9), 3),
        "metrics_fp32": metrics_fp32,
        "metrics_int8": metrics_int8,
        "auc_drop": round(auc_drop, 6),
        "max_abs_diff": max_abs_diff,
        "class_agreement": class_agreement,
        "max_allowed_auc_drop": max_auc_drop,
        "passed": bool(auc_drop <= max_auc_drop and class_agreement >= 0.90),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", default=str(ONNX_MODEL_FILE))
    parser.add_argument("--output", default=str(ONNX_QUANTIZED_MODEL_FILE))
    parser.add_argument("--report", default=str(ONNX_QUANTIZATION_REPORT))
    args = parser.parse_args(argv)
    report = quantize_and_report(args.fp32, args.output, args.report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    sys.exit(main())
