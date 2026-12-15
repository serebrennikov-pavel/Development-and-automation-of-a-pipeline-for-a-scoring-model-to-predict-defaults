"""Абстракция загрузки и инференса моделей (sklearn и ONNX Runtime)."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_scoring.config import (
    MODEL_FILE,
    NN_METADATA_FILE,
    NN_PREPROCESSOR_FILE,
    ONNX_QUANTIZED_MODEL_FILE,
)
from credit_scoring.features.build_features import MODEL_FEATURES, build_features
from credit_scoring.models.predict import load_model


class BasePredictor:
    """Базовый класс предиктора с единым интерфейсом predict_proba_df."""

    backend = "base"

    def __init__(self, model_path: str | Path, version: str | None = None) -> None:
        self.model_path = str(model_path)
        self.version = version or "v1"
        self.metadata: dict = {}

    def predict_proba_df(self, df_raw: pd.DataFrame) -> pd.Series:
        """Я возвращаю вероятности дефолта для датафрейма сырых признаков."""
        raise NotImplementedError

    def info(self) -> dict:
        """Я возвращаю описание загруженной модели и её метрик."""
        return {
            "backend": self.backend,
            "version": self.version,
            "path": self.model_path,
            "metrics": self.metadata.get("metrics", {}),
            "metadata": self.metadata,
        }


class SklearnPredictor(BasePredictor):
    """Предиктор для legacy-модели sklearn Pipeline, сохранённой через joblib."""

    backend = "sklearn"

    def __init__(self, model_path: str | Path, version: str | None = None) -> None:
        super().__init__(model_path, version)
        self.model = load_model(model_path)
        metadata_path = os.environ.get("MODEL_METADATA_PATH")
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, encoding="utf-8") as file:
                self.metadata = json.load(file)

    def predict_proba_df(self, df_raw: pd.DataFrame) -> pd.Series:
        """Я провожу сырые признаки через build_features и sklearn-пайплайн."""
        featured = build_features(df_raw)
        proba = self.model.predict_proba(featured)[:, 1]
        return pd.Series(proba, index=df_raw.index, name="default_probability")


class OnnxPredictor(BasePredictor):
    """Предиктор для нейросети в формате ONNX с внешним sklearn-препроцессором."""

    backend = "onnx"

    def __init__(
        self,
        onnx_path: str | Path,
        preprocessor_path: str | Path,
        version: str | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        import onnxruntime as ort

        super().__init__(onnx_path, version)
        self.preprocessor_path = str(preprocessor_path)
        self.preprocessor = joblib.load(preprocessor_path)
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, encoding="utf-8") as file:
                self.metadata = json.load(file)
        if version is None:
            self.version = str(self.metadata.get("version", Path(onnx_path).stem))

    def predict_proba_df(self, df_raw: pd.DataFrame) -> pd.Series:
        """Я провожу признаки через препроцессор и запускаю ONNX Runtime сессию."""
        featured = build_features(df_raw)
        transformed = self.preprocessor.transform(featured[MODEL_FEATURES])
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        matrix = np.asarray(transformed, dtype=np.float32)
        output = self.session.run(None, {self.input_name: matrix})[0]
        proba = np.asarray(output, dtype=np.float64).reshape(-1)
        return pd.Series(proba, index=df_raw.index, name="default_probability")

    def info(self) -> dict:
        """Я дополняю описание модели путём к препроцессору."""
        info = super().info()
        info["preprocessor_path"] = self.preprocessor_path
        return info


def _normalize_backend(value: str | None) -> str | None:
    if not value:
        return None
    lowered = value.strip().lower()
    if lowered in ("onnx", "onnxruntime"):
        return "onnx"
    if lowered in ("sklearn", "sk", "joblib"):
        return "sklearn"
    raise ValueError(f"Unknown MODEL_BACKEND: {value}")


def build_predictor_from_env(
    model_env: str = "MODEL_PATH",
    backend_env: str = "MODEL_BACKEND",
    preprocessor_env: str = "PREPROCESSOR_PATH",
    version_env: str = "MODEL_VERSION",
    metadata_env: str = "MODEL_METADATA_PATH",
    default_model_path: Path | None = None,
    default_backend: str | None = None,
) -> BasePredictor | None:
    """Я создаю предиктор по переменным окружения, поддерживая оба бэкенда."""
    model_path_value = os.environ.get(model_env)
    backend = _normalize_backend(os.environ.get(backend_env)) or _normalize_backend(default_backend)
    version = os.environ.get(version_env)
    metadata_path = os.environ.get(metadata_env) or str(NN_METADATA_FILE)

    if model_path_value:
        model_path = Path(model_path_value)
    elif backend == "sklearn":
        model_path = default_model_path or MODEL_FILE
    elif backend == "onnx":
        model_path = ONNX_QUANTIZED_MODEL_FILE
    elif ONNX_QUANTIZED_MODEL_FILE.exists() and NN_PREPROCESSOR_FILE.exists():
        model_path = ONNX_QUANTIZED_MODEL_FILE
        backend = backend or "onnx"
    else:
        model_path = default_model_path or MODEL_FILE

    if backend is None:
        backend = "onnx" if str(model_path).lower().endswith(".onnx") else "sklearn"
    if backend == "onnx":
        preprocessor_path = os.environ.get(preprocessor_env) or str(NN_PREPROCESSOR_FILE)
        return OnnxPredictor(
            model_path,
            preprocessor_path,
            version=version,
            metadata_path=metadata_path,
        )
    return SklearnPredictor(model_path, version=version)
