"""Модульные тесты функций расчёта метрик качества модели."""

import numpy as np

from credit_scoring.models.metrics import compute_metrics


def test_perfect_predictions_give_perfect_scores():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([0.05, 0.1, 0.9, 0.95, 0.2, 0.8])
    metrics = compute_metrics(y_true, y_proba)
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_constant_scores_give_random_auc():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_proba = np.full(6, 0.5)
    metrics = compute_metrics(y_true, y_proba)
    assert metrics["roc_auc"] == 0.5


def test_metric_keys_and_bounds():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 100)
    y_proba = rng.random(100)
    metrics = compute_metrics(y_true, y_proba)
    assert set(metrics) == {"roc_auc", "precision", "recall", "f1"}
    for value in metrics.values():
        assert 0.0 <= value <= 1.0
