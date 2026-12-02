"""Source-only robust calibration of a group-blind threshold mixture."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression

from .shift import tilt

THRESHOLDS = np.r_[0.025 * np.arange(1, 40), -np.inf, np.inf]
PERFORMANCE_BUDGET = 0.02


@dataclass
class ThresholdMixture:
    estimator: LogisticRegression
    weights: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        score = self.estimator.predict_proba(x)[:, 1]
        decision = (score[:, None] >= THRESHOLDS) @ self.weights
        return np.column_stack([1 - decision, decision])


def stress_scenarios(train: pd.DataFrame, calibration: pd.DataFrame) -> np.ndarray:
    mean, sd = train["AGEP"].mean(), train["AGEP"].std()
    return np.asarray(
        [np.ones(len(calibration))]
        + [tilt(calibration, mechanism, level, mean, sd)
           for mechanism in ("covariate", "subgroup_covariate")
           for level in (-1.0, -0.5, 0.5, 1.0)]
    )


def optimize_mixture(score: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     scenarios: np.ndarray, method: str) -> np.ndarray:
    decisions = (score[:, None] >= THRESHOLDS).astype(float)
    scenario_weights = scenarios[:1] if method == "safr_stationary" else scenarios
    n_epigraph = len(scenario_weights) if method == "safr_uniform" else 1
    k = len(THRESHOLDS)
    gaps = []
    accuracy_terms = []
    for w in scenario_weights:
        per_label = []
        for label in (0, 1):
            masks = [(groups == group) & (y == label) for group in ("1", "2")]
            if any(not mask.any() for mask in masks):
                raise ValueError("SAFR requires all SEX × label calibration cells")
            rates = [np.average(decisions[m], weights=w[m], axis=0) for m in masks]
            per_label.append(rates[0] - rates[1])
        gaps.append(per_label)
        tpr = np.average(decisions[y == 1], weights=w[y == 1], axis=0)
        fpr = np.average(decisions[y == 0], weights=w[y == 0], axis=0)
        accuracy_terms.append((tpr - fpr) / 2)

    a_ub, b_ub = [], []
    zero_epigraph = np.zeros(n_epigraph)
    baseline = int(np.argmin(abs(THRESHOLDS - 0.5)))
    for i, (rate_gaps, ba) in enumerate(zip(gaps, accuracy_terms, strict=True)):
        epigraph = zero_epigraph.copy()
        epigraph[i if n_epigraph > 1 else 0] = -1
        for signed_gap in rate_gaps:
            a_ub.extend([np.r_[signed_gap, epigraph], np.r_[-signed_gap, epigraph]])
            b_ub.extend([0.0, 0.0])
        a_ub.append(np.r_[-ba, zero_epigraph])
        b_ub.append(PERFORMANCE_BUDGET - ba[baseline])

    result = linprog(
        np.r_[-0.05 * accuracy_terms[0], np.full(n_epigraph, 1 / n_epigraph)],
        A_ub=a_ub, b_ub=b_ub, A_eq=[np.r_[np.ones(k), zero_epigraph]], b_eq=[1],
        bounds=(0, 1), method="highs",
    )
    if not result.success:
        raise RuntimeError(f"SAFR linear program failed: {result.message}")
    weights = np.clip(result.x[:k], 0, 1)
    return weights / weights.sum()


def fit_safr(x: np.ndarray, y: np.ndarray, scenarios: np.ndarray | None,
             method: str, calibration: tuple[np.ndarray, np.ndarray, np.ndarray]) -> ThresholdMixture:
    if scenarios is None:
        raise ValueError("SAFR requires source calibration scenarios")
    estimator = LogisticRegression(C=1.0, max_iter=350).fit(x, y)
    x_cal, y_cal, g_cal = calibration
    score = estimator.predict_proba(x_cal)[:, 1]
    weights = optimize_mixture(score, y_cal, g_cal, scenarios, method)
    return ThresholdMixture(estimator, weights)
