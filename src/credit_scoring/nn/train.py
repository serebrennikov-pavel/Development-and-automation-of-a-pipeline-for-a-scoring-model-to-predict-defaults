"""Обучение нейросетевой PD-модели (PyTorch MLP) с логированием в MLflow.

Я использую те же сконструированные признаки и ту же стратифицированную отложенную
выборку, что и для табличных моделей, чтобы сравнение метрик было корректным.
Преобразованные признаки сохраняются в preprocessor.joblib, а нейросеть в model.pt.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from credit_scoring.config import (
    MLFLOW_NN_EXPERIMENT_NAME,
    NN_MODEL_FILE,
    PROJECT_ROOT,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
)
from credit_scoring.features.build_features import MODEL_FEATURES
from credit_scoring.models.metrics import compute_metrics
from credit_scoring.models.train import build_preprocessor, split_data
from credit_scoring.nn.model import DefaultRiskMLP


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Я фиксирую все источники случайности для воспроизводимости обучения."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def transform_to_dense(preprocessor, features: pd.DataFrame) -> np.ndarray:
    """Я преобразую датафрейм признаков в плотную матрицу float32 через препроцессор."""
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=np.float32)


def _git_commit() -> str:
    """Я возвращаю короткий хеш текущего коммита для метаданных версии модели."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _log_to_mlflow(
    model: DefaultRiskMLP,
    preprocessor,
    artifacts_dir: Path,
    metrics: dict,
    metadata: dict,
    params: dict,
    version: str,
) -> str | None:
    """Я безопасно логирую параметры, метрики и артефакты нейросети в MLflow."""
    try:
        uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(MLFLOW_NN_EXPERIMENT_NAME)
        with mlflow.start_run(run_name=version) as run:
            flat_params = {
                **params,
                **{f"model_{key}": value for key, value in model.config().items()},
            }
            mlflow.log_params(flat_params)
            mlflow.log_metrics(metrics)
            for name in ("model.pt", "preprocessor.joblib", "metrics.json", "metadata.json"):
                path = artifacts_dir / name
                if path.exists():
                    mlflow.log_artifact(str(path))
            try:
                mlflow.pytorch.log_model(model, name="pytorch_model")
                mlflow.set_tag("has_torch_model_artifact", "true")
            except (
                Exception
            ) as exc:  # noqa: BLE001 - логирование артефактов не должно ломать обучение
                mlflow.set_tag("torch_model_logging_error", str(exc)[:200])
            return run.info.run_id
    except Exception as exc:  # noqa: BLE001
        print(f"MLflow logging skipped: {exc}")
        return None


def train_nn_model(
    df: pd.DataFrame,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    patience: int = 4,
    output_dir: Path | str | None = None,
    version: str | None = None,
    device: str | None = None,
    log_to_mlflow: bool = True,
) -> dict:
    """Я обучаю MLP, сохраняю артефакты и возвращаю словарь с метриками и путями."""
    set_seed(random_state)
    total_started = time.perf_counter()
    artifacts_dir = Path(output_dir) if output_dir is not None else NN_MODEL_FILE.parent
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X_train_raw, X_test_raw, y_train_all, y_test = split_data(
        df, test_size=test_size, random_state=random_state
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_raw,
        y_train_all,
        test_size=0.1,
        random_state=random_state,
        stratify=y_train_all,
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(X_tr)
    X_tr_arr = transform_to_dense(preprocessor, X_tr)
    X_val_arr = transform_to_dense(preprocessor, X_val)
    X_test_arr = transform_to_dense(preprocessor, X_test_raw)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(random_state)
    model = DefaultRiskMLP(
        input_dim=X_tr_arr.shape[1], hidden_dims=hidden_dims, dropout=dropout
    ).to(device)

    train_dataset = TensorDataset(
        torch.from_numpy(X_tr_arr), torch.from_numpy(y_tr.to_numpy(dtype=np.float32)).unsqueeze(1)
    )
    generator = torch.Generator().manual_seed(random_state)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator
    )

    pos_weight_value = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    val_tensor = torch.from_numpy(X_val_arr).to(device)
    y_val_np = y_val.to_numpy()

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model.logits(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)
            seen += len(batch_x)

        model.eval()
        with torch.no_grad():
            val_logits = model.logits(val_tensor).detach().cpu().numpy().reshape(-1)
        val_proba = 1.0 / (1.0 + np.exp(-val_logits))
        val_auc = float(roc_auc_score(y_val_np, val_proba))
        epoch_seconds = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(seen, 1), 6),
                "val_roc_auc": round(val_auc, 6),
                "seconds": round(epoch_seconds, 3),
            }
        )
        print(
            f"epoch {epoch:02d}/{epochs} loss={running_loss / max(seen, 1):.4f} "
            f"val_auc={val_auc:.4f} ({epoch_seconds:.2f}s)"
        )

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Ранняя остановка на эпохе {epoch}, лучшая эпоха {best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = (
            model(torch.from_numpy(X_test_arr).to(device)).detach().cpu().numpy().reshape(-1)
        )
    metrics = compute_metrics(y_test.to_numpy(), test_probs)
    metrics["best_val_roc_auc"] = round(best_val_auc, 6)
    metrics["train_seconds"] = round(time.perf_counter() - total_started, 3)

    created_at = datetime.now(timezone.utc).isoformat()
    if version is None:
        version = "nn-v1.0.0"

    checkpoint = {
        "state_dict": model.cpu().state_dict(),
        "config": model.config(),
    }
    torch.save(checkpoint, artifacts_dir / "model.pt")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    metadata = {
        "version": version,
        "created_at": created_at,
        "git_commit": _git_commit(),
        "architecture": model.config(),
        "feature_columns": list(MODEL_FEATURES),
        "input_dim": int(X_tr_arr.shape[1]),
        "threshold": 0.5,
        "metrics": metrics,
        "training": {
            "epochs_requested": epochs,
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "lr": lr,
            "pos_weight": round(pos_weight_value, 4),
            "test_size": test_size,
            "random_state": random_state,
            "device": device,
        },
        "history": history,
    }
    with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    params = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "dropout": dropout,
        "hidden_dims": list(hidden_dims),
    }
    run_id = None
    if log_to_mlflow:
        run_id = _log_to_mlflow(
            model, preprocessor, artifacts_dir, metrics, metadata, params, version
        )
    if run_id:
        metadata["mlflow_run_id"] = run_id
        with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "metrics": metrics,
        "metadata": metadata,
        "artifact_dir": str(artifacts_dir),
        "run_id": run_id,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE), help="Путь к очищенному CSV")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--version", default=None, help="Версия модели для metadata")
    parser.add_argument("--output-dir", default=str(NN_MODEL_FILE.parent))
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data)
    result = train_nn_model(
        df,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        output_dir=args.output_dir,
        version=args.version,
        log_to_mlflow=not args.no_mlflow,
    )
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
