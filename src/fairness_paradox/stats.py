"""Household resampling, ACS replicate sensitivity and domain-level contrasts."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .metrics import INTERVAL_METRICS


def _cell_totals(y, decision, groups, weight, inverse, households):
    cells = [(groups == g) & (y == label) & (weight > 0)
             for g in ("1", "2") for label in (0, 1)]
    mass = [np.bincount(inverse[cell], weights=weight[cell], minlength=households)
            for cell in cells]
    selected = [np.bincount(inverse[cell], weights=(weight * decision)[cell], minlength=households)
                for cell in cells]
    sizes = [np.bincount(inverse[cell], minlength=households) for cell in cells]
    return np.column_stack([*mass, *selected]), np.column_stack(sizes).astype(float)


def _rate(numerator, denominator, valid=True):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=(denominator > 0) & valid)


def _from_cells(cell_mass, positive, size, minimum):
    category = _rate(positive, cell_mass, size >= minimum)
    selection = _rate(positive.sum(2), cell_mass.sum(2), size.sum(2) >= minimum)
    errors = np.stack([positive[:, :, 0], cell_mass[:, :, 1] - positive[:, :, 1]], axis=2)
    group_error = _rate(errors.sum(2), cell_mass.sum(2), size.sum(2) >= minimum)
    gaps = np.abs(category[:, 0, :] - category[:, 1, :])
    balanced = 1 - _rate(errors.sum(1), cell_mass.sum(1)).mean(1)
    accuracy = 1 - _rate(errors.sum((1, 2)), cell_mass.sum((1, 2)))
    return np.column_stack([
        np.abs(selection[:, 0] - selection[:, 1]), gaps[:, 1], gaps.max(1),
        group_error.max(1), balanced, accuracy,
    ])


def metric_draws(y, decision, groups, weight, households, minimum, count, seed) -> np.ndarray:
    if not count:
        return np.empty((0, len(INTERVAL_METRICS)))
    _, inverse = np.unique(households, return_inverse=True)
    n_households = int(inverse.max()) + 1
    totals, sizes = _cell_totals(y, decision, groups, weight, inverse, n_households)
    rng = np.random.default_rng(seed)
    output = np.empty((count, len(INTERVAL_METRICS)))
    for start in range(0, count, 32):
        number = min(32, count - start)
        counts = np.vstack([np.bincount(rng.integers(n_households, size=n_households),
                                        minlength=n_households) for _ in range(number)])
        mass = counts @ totals
        n = (counts > 0).astype(float) @ sizes
        cell_mass = mass[:, :4].reshape(number, 2, 2)
        positive = mass[:, 4:].reshape(number, 2, 2)
        size = n.reshape(number, 2, 2)
        output[start:start + number] = _from_cells(cell_mass, positive, size, minimum)
    return output


def limits(values: np.ndarray) -> tuple[float, float]:
    valid = values[np.isfinite(values)]
    if len(valid) < max(20, 0.9 * len(values)):
        return np.nan, np.nan
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return float(lo), float(hi)


def survey_se(y, decision, groups, replicates, minimum, point) -> dict[str, float]:
    cells = np.column_stack([(groups == g) & (y == label)
                             for g in ("1", "2") for label in (0, 1)]).astype(float)
    n = replicates.shape[1]
    mass = (replicates.T @ cells).reshape(n, 2, 2)
    predicted = (replicates.T @ (decision[:, None] * cells)).reshape(n, 2, 2)
    sizes = ((replicates.T > 0).astype(float) @ cells).reshape(n, 2, 2)
    estimates = _from_cells(mass, predicted, sizes, minimum)
    differences = estimates - [point[m] for m in INTERVAL_METRICS]
    se = (4 / 80 * (differences ** 2).sum(axis=0)) ** 0.5
    return dict(zip(INTERVAL_METRICS, se, strict=True))


def holm(pvalues: list[float]) -> np.ndarray:
    values = np.asarray(pvalues)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * (len(order) - np.arange(len(order)))))
    return adjusted


def domain_comparisons(contrasts: pd.DataFrame) -> pd.DataFrame:
    if contrasts.empty:
        return pd.DataFrame()
    rows = []
    real = contrasts[contrasts.protocol.isin(["geographic", "temporal"])]
    for (task, method, comparator, metric, protocol, role), frame in real.groupby(
        ["task", "method", "comparator", "metric", "protocol", "role"]
    ):
        # Repeated seeds describe the same domain. Time points within one state
        # are descriptive and share geography, so no sign test is reported there.
        effects = frame.groupby("domain")["effect"].mean().dropna().to_numpy()
        if not len(effects):
            continue
        nonzero = effects[effects != 0]
        pvalue = np.nan
        if protocol == "geographic" and role == "held_out" and len(nonzero) >= 2:
            pvalue = binomtest(int((nonzero < 0).sum()), len(nonzero)).pvalue
        rows.append(dict(task=task, method=method, comparator=comparator, metric=metric, protocol=protocol, role=role,
                         domains=len(effects), mean_effect=effects.mean(),
                         median_effect=np.median(effects), p_value=pvalue, holm_p=np.nan))
    result = pd.DataFrame(rows)
    if not result.empty:
        eligible = result["p_value"].notna()
        result.loc[eligible, "holm_p"] = holm(result.loc[eligible, "p_value"].tolist())
    return result
