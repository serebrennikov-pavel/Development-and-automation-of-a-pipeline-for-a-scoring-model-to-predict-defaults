"""Обучение PD-модели: sklearn-пайплайн, подбор гиперпараметров и логирование в MLflow.

Этот модуль реализует стадию 'train' DVC-пайплайна. Гиперпараметры считываются
из params.yaml (отслеживается DVC); метрики, артефакты и сама модель логируются
в MLflow Tracking, а обученный пайплайн экспортируется в models/model.joblib
для использования в DVC и Docker-образе.

Использование:
    python -m credit_scoring.models.train [--params params.yaml] [--data CSV]
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_scoring.config import (
    FIGURES_DIR,
    METRICS_FILE,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_FILE,
    PARAMS_FILE,
    PROCESSED_DATA_FILE,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from credit_scoring.features.build_features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    build_features,
)
from credit_scoring.models.metrics import compute_metrics, plot_roc_curve

DEFAULT_PARAM_GRIDS: dict[str, dict] = {
    "logistic": {"C": [0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
    "gboost": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 1.0],
    },
    "xgboost": {
        "n_estimators": [200, 400, 600],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
    },
    "lightgbm": {
        "n_estimators": [200, 400],
        "learning_rate": [0.03, 0.05, 0.1],
        "num_leaves": [31, 63],
        "max_depth": [-1, 6],
    },
}


@dataclass
class TrainResult:
    """Результат одного прогона обучения модели."""

    model: Pipeline
    metrics: dict[str, float]
    best_params: dict
    run_id: str


def load_params(params_path: Path | str = PARAMS_FILE) -> dict:
    """Загружает секцию 'train' из файла params.yaml (отслеживается DVC)."""
    with open(params_path, encoding="utf-8") as file:
        params = yaml.safe_load(file)
    return params.get("train", {})


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Стратифицированное разбиение на train/test после расчёта новых признаков."""
    featured = build_features(df)
    X = featured[ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = featured[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """ColumnTransformer: медианный импьютер + скейлер для чисел, импьютер + OneHot для категорий."""
    numeric_features = numeric_features or ENGINEERED_NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_estimator(
    model_type: str, random_state: int = RANDOM_STATE, scale_pos_weight: float | None = None
):
    """Создаёт экземпляр классификатора для заданного типа модели *model_type*."""
    if model_type == "logistic":
        return LogisticRegression(max_iter=2000, random_state=random_state)
    if model_type == "gboost":
        return GradientBoostingClassifier(random_state=random_state)
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=random_state, eval_metric="logloss", scale_pos_weight=scale_pos_weight
        )
    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            random_state=random_state, verbose=-1, scale_pos_weight=scale_pos_weight
        )
    raise ValueError(f"Unknown model_type: {model_type!r}")


def build_pipeline(
    model_type: str, random_state: int = RANDOM_STATE, **estimator_kwargs
) -> Pipeline:
    """Собирает полный sklearn-пайплайн: предобработка признаков + классификатор."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_estimator(model_type, random_state, **estimator_kwargs)),
        ]
    )


def build_search(
    pipeline: Pipeline,
    search: str,
    param_grid: dict | None,
    model_type: str,
    random_state: int = RANDOM_STATE,
    n_iter: int = 8,
):
    """Оборачивает пайплайн в GridSearchCV или RandomizedSearchCV; при 'none' возвращает сам пайплайн."""
    if search == "none" or not param_grid:
        return pipeline
    prefixed = {f"model__{key}": value for key, value in param_grid.items()}
    if search == "grid":
        return GridSearchCV(pipeline, prefixed, cv=5, scoring="roc_auc", n_jobs=-1)
    if search == "random":
        return RandomizedSearchCV(
            pipeline,
            prefixed,
            n_iter=n_iter,
            cv=3,
            scoring="roc_auc",
            n_jobs=-1,
            random_state=random_state,
        )
    raise ValueError(f"Unknown search strategy: {search!r}")


def train_model(
    df: pd.DataFrame,
    model_type: str = "logistic",
    param_grid: dict | None = None,
    search: str = "grid",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    n_iter: int = 8,
    run_name: str | None = None,
    tracking_uri: str | None = None,
) -> TrainResult:
    """Обучает одну конфигурацию модели и логирует параметры, метрики и артефакты в MLflow."""
    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    pipeline = build_pipeline(model_type, random_state, scale_pos_weight=scale_pos_weight)
    grid = param_grid or DEFAULT_PARAM_GRIDS.get(model_type)
    estimator = build_search(pipeline, search, grid, model_type, random_state, n_iter)

    uri = tracking_uri or f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    run_name = run_name or f"{model_type}_{search}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "model_type": model_type,
                "search": search,
                "test_size": test_size,
                "random_state": random_state,
                "scale_pos_weight": round(scale_pos_weight, 3),
            }
        )
        estimator.fit(X_train, y_train)

        if isinstance(estimator, (GridSearchCV, RandomizedSearchCV)):
            best_model = estimator.best_estimator_
            best_params = estimator.best_params_
            mlflow.log_params(best_params)
            mlflow.log_metric("cv_best_roc_auc", float(estimator.best_score_))
        else:
            best_model = estimator
            best_params = {}

        y_proba = best_model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_proba)
        mlflow.log_metrics(metrics)

        roc_path = plot_roc_curve(
            y_test,
            y_proba,
            FIGURES_DIR / f"roc_curve_{run_name}.png",
            title=f"ROC curve — {run_name}",
        )
        mlflow.log_artifact(str(roc_path))
        mlflow.sklearn.log_model(
            best_model,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        print(f"[{run_name}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        return TrainResult(best_model, metrics, best_params, run.info.run_id)


def export_model(
    model: Pipeline,
    metrics: dict[str, float],
    model_path: Path | str = MODEL_FILE,
    metrics_path: Path | str = METRICS_FILE,
) -> Path:
    """Сохраняет обученный пайплайн (joblib) и его метрики качества (json) на диск."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Model exported to {model_path}; metrics to {metrics_path}")
    return model_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=str(PARAMS_FILE), help="Путь к файлу params.yaml")
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE), help="Путь к очищенному CSV")
    args = parser.parse_args(argv)

    params = load_params(args.params)
    model_type = params.get("model_type", "logistic")
    df = pd.read_csv(args.data)

    result = train_model(
        df,
        model_type=model_type,
        param_grid=params.get("param_grid") or DEFAULT_PARAM_GRIDS.get(model_type),
        search=params.get("search", "grid"),
        test_size=params.get("test_size", TEST_SIZE),
        random_state=params.get("random_state", RANDOM_STATE),
        n_iter=params.get("n_iter", 8),
        run_name=f"dvc_{model_type}",
    )
    export_model(result.model, result.metrics)


if __name__ == "__main__":
    sys.exit(main())
