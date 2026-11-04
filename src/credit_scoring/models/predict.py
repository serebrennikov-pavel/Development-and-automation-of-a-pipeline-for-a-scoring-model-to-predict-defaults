"""Вспомогательные функции инференса: загрузка обученного пайплайна и скоринг клиентов.

Обученный sklearn-пайплайн ожидает на вход сконструированные признаки, поэтому
сырые входные данные клиента предварительно проходят через цепочку 'build_features'.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_scoring.config import MODEL_FILE
from credit_scoring.features.build_features import build_features

DEFAULT_THRESHOLD = 0.5


def load_model(model_path: Path | str = MODEL_FILE) -> Pipeline:
    """Загружает обученный sklearn-пайплайн, экспортированный на этапе обучения."""
    return joblib.load(model_path)


def predict_proba_df(model: Pipeline, df_raw: pd.DataFrame) -> pd.Series:
    """Рассчитывает вероятности дефолта для датафрейма с сырыми признаками клиентов."""
    featured = build_features(df_raw)
    proba = model.predict_proba(featured)[:, 1]
    return pd.Series(proba, index=df_raw.index, name="default_probability")


def predict_from_dict(model: Pipeline, payload: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Оценивает одного клиента по словарю его сырых признаков."""
    df = pd.DataFrame([payload])
    probability = float(predict_proba_df(model, df).iloc[0])
    return {
        "default_prediction": int(probability >= threshold),
        "default_probability": round(probability, 6),
    }
