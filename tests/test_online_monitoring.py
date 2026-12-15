"""Тесты мониторинга дрифта (PSI, Evidently), деградации качества и правил переобучения."""

import json

import numpy as np
import pandas as pd

from credit_scoring.monitoring.drift_evidently import (
    population_stability_index,
    run_evidently_report,
)
from credit_scoring.monitoring.performance_monitor import (
    detect_performance_decay,
    evaluate_performance,
)
from credit_scoring.retraining.promotion import evaluate_candidate
from credit_scoring.retraining.triggers import TriggerConfig, should_retrain


def test_psi_identical_and_shifted_distributions():
    rng = np.random.default_rng(1)
    base = rng.normal(0.0, 1.0, 1000)
    shifted = rng.normal(1.0, 1.0, 1000)
    assert population_stability_index(base, base) < 1e-6
    assert population_stability_index(base, shifted) > 0.25


def test_detect_performance_decay():
    baseline = {"roc_auc": 0.80, "f1": 0.55}
    current = {"roc_auc": 0.70, "f1": 0.40}
    result = detect_performance_decay(baseline, current)
    assert result["performance_decay"] is True
    assert result["auc_drop"] > 0.05
    no_decay = detect_performance_decay(baseline, {"roc_auc": 0.795, "f1": 0.54})
    assert no_decay["performance_decay"] is False


def test_evidently_report_generates_html_and_summary(valid_df, tmp_path):
    reference = pd.concat([valid_df] * 4, ignore_index=True)
    current = reference.copy()
    current["LIMIT_BAL"] = current["LIMIT_BAL"] * 2
    summary = run_evidently_report(
        reference,
        current,
        target="default",
        output_dir=tmp_path,
        drift_share_threshold=0.3,
        psi_threshold=0.2,
    )
    assert (tmp_path / "evidently_report.html").exists()
    assert (tmp_path / "evidently_report.json").exists()
    assert (tmp_path / "latest_summary.json").exists()
    assert "share_of_drifted_columns" in summary
    assert "feature_psi" in summary
    assert summary["drift_detected"] is True


def test_should_retrain_triggers():
    decision = should_retrain(
        drift_report={"drift_detected": True, "feature_psi": {"LIMIT_BAL": 0.5}},
        performance_report={},
        new_rows=0,
        config=TriggerConfig(),
    )
    assert decision["should_retrain"] is True
    assert any("psi" in reason for reason in decision["reasons"])
    skipped = should_retrain(
        drift_report={"drift_detected": False, "feature_psi": {"LIMIT_BAL": 0.05}},
        performance_report={"performance_decay": False},
        new_rows=100,
        config=TriggerConfig(),
    )
    assert skipped["should_retrain"] is False
    forced = should_retrain(force=True)
    assert forced["should_retrain"] is True


def test_evaluate_candidate_promotion():
    champion = {"roc_auc": 0.78, "f1": 0.50}
    good = evaluate_candidate(champion, {"roc_auc": 0.79, "f1": 0.52})
    assert good["promote"] is True
    worse = evaluate_candidate(champion, {"roc_auc": 0.70, "f1": 0.40})
    assert worse["promote"] is False
    assert worse["reasons"]
    weak = evaluate_candidate({}, {"roc_auc": 0.5, "f1": 0.2})
    assert weak["promote"] is False


class _StubPredictor:
    """Заглушка предиктора для теста мониторинга качества."""

    def predict_proba_df(self, df: pd.DataFrame) -> pd.Series:
        probabilities = 1.0 / (1.0 + np.exp(-(df["PAY_0"].to_numpy() * 0.5 - 1.0)))
        return pd.Series(probabilities, index=df.index)


def test_evaluate_performance_report(valid_df, tmp_path):
    data_path = tmp_path / "data.csv"
    pd.concat([valid_df] * 4, ignore_index=True).to_csv(data_path, index=False)
    report = evaluate_performance(
        _StubPredictor(),
        data_path=data_path,
        baseline_metrics={"roc_auc": 0.75, "f1": 0.5},
        n_batches=2,
        batch_size=30,
        output_dir=tmp_path,
    )
    assert report["n_batches"] == 2
    assert "current_metrics" in report
    saved = json.loads((tmp_path / "performance_decay_report.json").read_text(encoding="utf-8"))
    assert saved["performance_decay"] == report["performance_decay"]
