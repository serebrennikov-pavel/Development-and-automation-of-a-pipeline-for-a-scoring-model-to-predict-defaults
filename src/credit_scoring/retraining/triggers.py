"""Логика принятия решения о переобучении по дрифту, метрикам и объёму новых данных."""

from dataclasses import dataclass


@dataclass
class TriggerConfig:
    """Пороговые значения для запуска переобучения."""

    drift_share_threshold: float = 0.3
    psi_threshold: float = 0.25
    auc_drop_threshold: float = 0.05
    f1_drop_threshold: float = 0.05
    min_new_rows: int = 5000


def should_retrain(
    drift_report: dict | None = None,
    performance_report: dict | None = None,
    new_rows: int = 0,
    force: bool = False,
    config: TriggerConfig | None = None,
) -> dict:
    """Я проверяю все триггеры переобучения и возвращаю решение с причинами."""
    config = config or TriggerConfig()
    reasons: list[str] = []
    if force:
        reasons.append("forced_by_operator")

    drift_report = drift_report or {}
    performance_report = performance_report or {}

    if drift_report.get("drift_detected"):
        reasons.append("drift_detected")
    drift_share = drift_report.get("share_of_drifted_columns")
    if drift_share is not None and float(drift_share) >= config.drift_share_threshold:
        reasons.append(f"drift_share {float(drift_share):.3f} >= {config.drift_share_threshold}")
    feature_psi = drift_report.get("feature_psi") or {}
    max_psi = max((float(v) for v in feature_psi.values()), default=0.0)
    score_psi = drift_report.get("score_psi")
    if score_psi is not None:
        max_psi = max(max_psi, float(score_psi))
    if max_psi >= config.psi_threshold:
        reasons.append(f"max_psi {max_psi:.4f} >= {config.psi_threshold}")
    if drift_report.get("drift_detected") and max_psi >= config.psi_threshold:
        reasons = [r for r in reasons if r not in ("drift_detected",)]

    if performance_report.get("performance_decay"):
        reasons.append("performance_decay")
    auc_drop = performance_report.get("auc_drop")
    if auc_drop is not None and float(auc_drop) >= config.auc_drop_threshold:
        reasons.append(f"auc_drop {float(auc_drop):.4f} >= {config.auc_drop_threshold}")
    if new_rows >= config.min_new_rows:
        reasons.append(f"new_rows {new_rows} >= {config.min_new_rows}")
    reasons = list(dict.fromkeys(reasons))
    return {
        "should_retrain": bool(reasons),
        "reasons": reasons,
        "new_rows": int(new_rows),
        "max_psi": round(max_psi, 4),
    }
