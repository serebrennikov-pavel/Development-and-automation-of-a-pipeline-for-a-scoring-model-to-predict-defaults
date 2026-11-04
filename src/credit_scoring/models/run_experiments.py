"""Запуск серии экспериментов (>= 5 прогонов в MLflow) и выбор лучшей модели.

Конфигурации: базовая логистическая регрессия, логистическая регрессия + GridSearchCV,
градиентный бустинг + RandomizedSearchCV, XGBoost + RandomizedSearchCV,
LightGBM + RandomizedSearchCV. Каждый запуск логирует параметры, метрики,
график ROC-кривой и сериализованную модель в MLflow; лучшая модель (по ROC-AUC
на тестовой выборке) экспортируется в папку models/ для DVC и Docker-образа.

Использование:
    python -m credit_scoring.models.run_experiments [--data CSV] [--n-iter 8]
"""

import argparse
import sys

import pandas as pd

from credit_scoring.config import (
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)
from credit_scoring.models.train import DEFAULT_PARAM_GRIDS, export_model, train_model

EXPERIMENT_CONFIGS = [
    {
        "run_name": "logistic_baseline",
        "model_type": "logistic",
        "search": "none",
        "param_grid": None,
    },
    {
        "run_name": "logistic_grid",
        "model_type": "logistic",
        "search": "grid",
        "param_grid": DEFAULT_PARAM_GRIDS["logistic"],
    },
    {
        "run_name": "gboost_random",
        "model_type": "gboost",
        "search": "random",
        "param_grid": DEFAULT_PARAM_GRIDS["gboost"],
    },
    {
        "run_name": "xgboost_random",
        "model_type": "xgboost",
        "search": "random",
        "param_grid": DEFAULT_PARAM_GRIDS["xgboost"],
    },
    {
        "run_name": "lightgbm_random",
        "model_type": "lightgbm",
        "search": "random",
        "param_grid": DEFAULT_PARAM_GRIDS["lightgbm"],
    },
]


def run_experiments(
    data_path: str = str(PROCESSED_DATA_FILE),
    n_iter: int = 8,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Выполняет все конфигурации экспериментов и возвращает сводную таблицу метрик."""
    df = pd.read_csv(data_path)
    rows = []
    results = {}
    for config in EXPERIMENT_CONFIGS:
        result = train_model(
            df,
            model_type=config["model_type"],
            param_grid=config["param_grid"],
            search=config["search"],
            test_size=test_size,
            random_state=random_state,
            n_iter=n_iter,
            run_name=config["run_name"],
        )
        results[config["run_name"]] = result
        rows.append({"run_name": config["run_name"], **result.metrics})

    summary = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS_DIR / "experiment_summary.csv", index=False)

    best_name = summary.iloc[0]["run_name"]
    best = results[best_name]
    export_model(best.model, best.metrics)
    print(f"\nBest experiment: {best_name} (ROC-AUC = {best.metrics['roc_auc']:.4f})")
    print(summary.to_string(index=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE))
    parser.add_argument("--n-iter", type=int, default=8)
    args = parser.parse_args(argv)
    run_experiments(data_path=args.data, n_iter=args.n_iter)


if __name__ == "__main__":
    sys.exit(main())
