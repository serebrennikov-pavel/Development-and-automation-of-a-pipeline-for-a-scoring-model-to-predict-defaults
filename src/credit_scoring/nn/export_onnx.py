"""Экспорт обученной PyTorch-нейросети в формат ONNX."""

import argparse
import json
import sys
from pathlib import Path

import torch

from credit_scoring.config import NN_MODEL_FILE, ONNX_MODEL_FILE
from credit_scoring.nn.model import load_nn_checkpoint


def export_model_to_onnx(
    model_path: Path | str = NN_MODEL_FILE,
    output_path: Path | str = ONNX_MODEL_FILE,
    opset_version: int = 17,
) -> dict:
    """Я экспортирую модель в ONNX с динамической размерностью батча и проверяю файл."""
    model_path = Path(model_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_nn_checkpoint(model_path, device="cpu")
    input_dim = model.input_dim
    dummy = torch.zeros((1, input_dim), dtype=torch.float32)

    export_kwargs = {
        "input_names": ["features"],
        "output_names": ["default_probability"],
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "default_probability": {0: "batch_size"},
        },
        "opset_version": opset_version,
        "dynamo": False,
    }
    with torch.no_grad():
        torch.onnx.export(model, (dummy,), str(output_path), **export_kwargs)

    try:
        import onnx

        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        opset = onnx_model.opset_import[0].version if onnx_model.opset_import else opset_version
    except Exception as exc:  # noqa: BLE001 - проверка onnx не должна скрывать ошибку экспорта
        raise RuntimeError(f"ONNX checker failed: {exc}") from exc

    info = {
        "model_path": str(model_path),
        "onnx_path": str(output_path),
        "input_dim": int(input_dim),
        "opset_version": int(opset),
        "size_bytes": output_path.stat().st_size,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 4),
    }
    meta_path = output_path.parent / "onnx_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2, ensure_ascii=False)
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(NN_MODEL_FILE))
    parser.add_argument("--output", default=str(ONNX_MODEL_FILE))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)
    info = export_model_to_onnx(args.model, args.output, args.opset)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
