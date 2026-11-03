"""Inference helpers: load the exported pipeline and score clients.

The fitted sklearn pipeline expects the *engineered* feature set, so raw
client payloads go through the same 'build_features' chain used in training.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_scoring.config import MODEL_FILE
from credit_scoring.features.build_features import build_features

DEFAULT_THRESHOLD = 0.5


def load_model(model_path: Path | str = MODEL_FILE) -> Pipeline:
    """Load the fitted sklearn pipeline exported by the training stage."""
    return joblib.load(model_path)


def predict_proba_df(model: Pipeline, df_raw: pd.DataFrame) -> pd.Series:
    """Score a dataframe of raw (non-engineered) client features."""
    featured = build_features(df_raw)
    proba = model.predict_proba(featured)[:, 1]
    return pd.Series(proba, index=df_raw.index, name="default_probability")


def predict_from_dict(model: Pipeline, payload: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Score a single client given as a dict of raw features."""
    df = pd.DataFrame([payload])
    probability = float(predict_proba_df(model, df).iloc[0])
    return {
        "default_prediction": int(probability >= threshold),
        "default_probability": round(probability, 6),
    }
