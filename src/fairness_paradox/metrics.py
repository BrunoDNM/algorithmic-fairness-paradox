"""Survey-weighted estimands and small-cell safeguards."""

import numpy as np
from sklearn.metrics import roc_auc_score

DISPARITIES = ("dp", "eopp", "eo", "worst_error")
INTERVAL_METRICS = (*DISPARITIES, "balanced_accuracy", "accuracy")


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else np.nan


def confusion(y: np.ndarray, decision: np.ndarray, w: np.ndarray) -> tuple[float, ...]:
    return (
        np.dot(w * (1 - y), 1 - decision),
        np.dot(w * (1 - y), decision),
        np.dot(w * y, 1 - decision),
        np.dot(w * y, decision),
    )


def disparity(group_rows: list[dict], expected_groups: int, strict: bool) -> dict[str, float]:
    def spread(metric: str, maximum: bool = False) -> float:
        values = np.asarray([row[metric] for row in group_rows], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 2 or (strict and len(values) != expected_groups):
            return np.nan
        return float(values.max() if maximum else np.ptp(values))

    tpr_gap, fpr_gap = spread("tpr"), spread("fpr")
    return {
        "dp": spread("selection"), "eopp": tpr_gap,
        "eo": float(np.maximum(tpr_gap, fpr_gap)), "worst_error": spread("error", maximum=True),
    }


def evaluate(
    y: np.ndarray, decision: np.ndarray, score: np.ndarray | None, groups: np.ndarray,
    w: np.ndarray, minimum: int, expected: tuple[str, ...] | None = ("1", "2"),
    *, details: bool = True,
) -> tuple[dict[str, float], list[dict]]:
    tn, fp, fn, tp = confusion(y, decision, w)
    total = tn + fp + fn + tp
    tpr, fpr = ratio(tp, tp + fn), ratio(fp, tn + fp)
    metrics = {
        "accuracy": ratio(tp + tn, total), "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "precision": ratio(tp, tp + fp), "recall": tpr, "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "prevalence": ratio(tp + fn, total),
    }
    if details:
        metrics.update(auc=np.nan, log_loss=np.nan, brier=np.nan)
        if score is not None:
            p = np.clip(score, 1e-15, 1 - 1e-15)
            metrics.update(log_loss=ratio(np.dot(w, -np.where(y == 1, np.log(p), np.log1p(-p))), total),
                           brier=ratio(np.dot(w, (score - y) ** 2), total))
            if np.isfinite(tpr) and np.isfinite(fpr):
                metrics["auc"] = roc_auc_score(y, score, sample_weight=w)

    group_rows = []
    for group in np.unique(groups) if expected is None else expected:
        selected = (groups == group) & (w > 0)
        labels, weights = y[selected], w[selected]
        n, positives = len(labels), int(labels.sum())
        negatives = n - positives
        tn, fp, fn, tp = confusion(labels, decision[selected], weights)
        weight = weights.sum()
        effective = ratio(weight ** 2, np.dot(weights, weights))
        row = {
            "group": group, "n": n, "positives": positives, "negatives": negatives,
            "weight": weight, "effective_n": effective, "prevalence": ratio(tp + fn, weight),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "selection": ratio(tp + fp, weight) if n >= minimum else np.nan,
            "tpr": ratio(tp, tp + fn) if positives >= minimum else np.nan,
            "fpr": ratio(fp, fp + tn) if negatives >= minimum else np.nan,
            "error": ratio(fp + fn, weight) if n >= minimum else np.nan,
            "unstable": min(positives, negatives) < minimum or not effective >= minimum,
            "ece": np.nan, "calibration_bias": np.nan,
        }
        if details and score is not None and n >= minimum:
            s = score[selected]
            bins = np.minimum((10 * s).astype(int), 9)
            residual = (s - labels) * weights
            row["calibration_bias"] = ratio(residual.sum(), weight)
            row["ece"] = ratio(np.abs(np.bincount(bins, weights=residual, minlength=10)).sum(), weight)
        group_rows.append(row)
    metrics.update(disparity(group_rows, len(expected or ()), expected is not None))
    return metrics, group_rows
