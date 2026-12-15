"""Тесты нейросетевой модели, экспорта в ONNX, валидации и квантизации."""

import json

import numpy as np
import pandas as pd
import torch

from credit_scoring.nn.export_onnx import export_model_to_onnx
from credit_scoring.nn.model import DefaultRiskMLP
from credit_scoring.nn.quantize import quantize_and_report
from credit_scoring.nn.train import train_nn_model
from credit_scoring.nn.validate_onnx import validate_onnx_model


def _small_dataset(valid_df) -> pd.DataFrame:
    df = pd.concat([valid_df] * 10, ignore_index=True)
    df["default"] = (np.arange(len(df)) % 3 == 0).astype(int)
    return df


def test_mlp_forward_returns_probabilities():
    model = DefaultRiskMLP(input_dim=5, hidden_dims=(16, 8), dropout=0.0)
    model.eval()
    output = model(torch.randn(4, 5))
    assert output.shape == (4, 1)
    assert float(output.min()) >= 0.0
    assert float(output.max()) <= 1.0


def test_onnx_export_validation_and_quantization(valid_df, tmp_path):
    df = _small_dataset(valid_df)
    data_path = tmp_path / "data.csv"
    df.to_csv(data_path, index=False)

    nn_dir = tmp_path / "nn"
    result = train_nn_model(
        df,
        epochs=2,
        batch_size=64,
        hidden_dims=(16, 8),
        patience=2,
        output_dir=nn_dir,
        version="test-nn",
        device="cpu",
        log_to_mlflow=False,
    )
    assert (nn_dir / "model.pt").exists()
    assert (nn_dir / "preprocessor.joblib").exists()
    assert result["metrics"]["roc_auc"] >= 0.0

    onnx_dir = tmp_path / "onnx"
    export_info = export_model_to_onnx(nn_dir / "model.pt", onnx_dir / "nn_model.onnx")
    assert onnx_dir.joinpath("nn_model.onnx").stat().st_size == export_info["size_bytes"]

    report_path = onnx_dir / "validation_report.json"
    report = validate_onnx_model(
        model_path=nn_dir / "model.pt",
        onnx_path=onnx_dir / "nn_model.onnx",
        preprocessor_path=nn_dir / "preprocessor.joblib",
        data_path=data_path,
        report_path=report_path,
    )
    assert report["passed"] is True
    assert report["max_abs_diff"] <= report["tolerance"]
    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is True
    assert "batch_1" in report["dynamic_batch_checks"]

    quantized_path = onnx_dir / "nn_model_int8.onnx"
    q_report = quantize_and_report(
        fp32_path=onnx_dir / "nn_model.onnx",
        quantized_path=quantized_path,
        report_path=onnx_dir / "quantization_report.json",
        preprocessor_path=nn_dir / "preprocessor.joblib",
        data_path=data_path,
    )
    assert quantized_path.exists()
    assert "metrics_int8" in q_report
    assert q_report["fp32_size_bytes"] > 0
    assert q_report["quantized_size_bytes"] > 0
