"""Правила автоматического продвижения кандидата новой модели в продакшен."""


def evaluate_candidate(
    champion_metrics: dict | None,
    candidate_metrics: dict,
    min_roc_auc: float = 0.70,
    max_auc_drop: float = 0.01,
    max_f1_drop: float = 0.02,
) -> dict:
    """Я сравниваю кандидата с текущей чемпионской моделью и решаю, продвигать ли его."""
    candidate_metrics = candidate_metrics or {}
    champion_metrics = champion_metrics or {}
    candidate_auc = float(candidate_metrics.get("roc_auc", 0.0))
    candidate_f1 = float(candidate_metrics.get("f1", 0.0))
    champion_auc = float(champion_metrics.get("roc_auc", 0.0))
    champion_f1 = float(champion_metrics.get("f1", 0.0))

    reasons: list[str] = []
    if candidate_auc < min_roc_auc:
        reasons.append(f"candidate roc_auc {candidate_auc:.4f} < min {min_roc_auc}")
    if champion_metrics:
        if candidate_auc < champion_auc - max_auc_drop:
            reasons.append(
                f"candidate roc_auc {candidate_auc:.4f} < "
                f"champion {champion_auc:.4f} - {max_auc_drop}"
            )
        if candidate_f1 < champion_f1 - max_f1_drop:
            reasons.append(
                f"candidate f1 {candidate_f1:.4f} < champion {champion_f1:.4f} - {max_f1_drop}"
            )
    promote = not reasons
    if promote:
        reasons.append("candidate meets quality and regression thresholds")
    return {
        "promote": promote,
        "reasons": reasons,
        "candidate_metrics": candidate_metrics,
        "champion_metrics": champion_metrics,
        "deltas": {
            "roc_auc": round(candidate_auc - champion_auc, 6),
            "f1": round(candidate_f1 - champion_f1, 6),
        },
        "thresholds": {
            "min_roc_auc": min_roc_auc,
            "max_auc_drop": max_auc_drop,
            "max_f1_drop": max_f1_drop,
        },
    }
