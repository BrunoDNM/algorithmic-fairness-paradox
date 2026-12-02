"""Controlled shifts and measurements computed without target outcomes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, jensenshannon
from scipy.special import expit, logit
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression

from .data import NUMERICAL, group_values


MECHANISMS = ("covariate", "composition", "subgroup_covariate", "conditional")
PREDICTORS = ("mean_js", "max_js", "mean_psi", "age_wasserstein", "group_js",
              "decision_rate_change", "decision_group_gap_change")


@dataclass
class Stress:
    mechanism: str
    intensity: float
    weight: np.ndarray
    labels: np.ndarray | None = None
    reference_labels: np.ndarray | None = None


def tilt(frame: pd.DataFrame, mechanism: str, intensity: float, age_mean: float, age_sd: float) -> np.ndarray:
    age = np.clip((frame["AGEP"].to_numpy() - age_mean) / max(age_sd, 1), -2.5, 2.5)
    group = np.where(group_values(frame) == "2", 1.0, -1.0)
    if mechanism == "composition":
        direction = group
    elif mechanism == "subgroup_covariate":
        direction = age * group
    elif mechanism == "covariate":
        direction = age
    else:
        raise ValueError(f"Unknown tilt {mechanism}")
    return np.exp(intensity * direction)


def synthetic_worlds(
    train: pd.DataFrame, test: pd.DataFrame, x_train: np.ndarray, x_test: np.ndarray,
    levels: tuple[float, ...], seed: int,
):
    if not levels:
        return
    mean, sd = train["AGEP"].mean(), train["AGEP"].std()
    base = test["PWGTP"].to_numpy(dtype=float)
    model = LogisticRegression(max_iter=350).fit(x_train, train["label"])
    base_logits = logit(np.clip(model.predict_proba(x_test)[:, 1], 1e-6, 1 - 1e-6))
    uniform = np.random.default_rng(seed).random(len(test))
    null_labels = (uniform < expit(base_logits)).astype(int)
    group = np.where(group_values(test) == "2", 1, -1)
    for mechanism in MECHANISMS:
        for level in levels:
            if mechanism == "conditional":
                altered = (uniform < expit(base_logits + level * group)).astype(int)
                yield Stress(mechanism, level, base, altered, null_labels)
            else:
                weights = base * tilt(test, mechanism, level, mean, sd)
                yield Stress(mechanism, level, weights * (base.sum() / weights.sum()))


def distribution(values: pd.Series, weights: np.ndarray, kind: str, source: pd.Series) -> pd.Series:
    if kind == "continuous":
        edges = np.unique(source.dropna().quantile(np.linspace(0.1, 0.9, 9)))
        values = pd.cut(values, [-np.inf, *edges, np.inf], labels=False)
    values = values.astype("string").fillna("<missing>")
    return pd.Series(weights).groupby(values.reset_index(drop=True)).sum()


def divergences(source: pd.Series, target: pd.Series) -> tuple[float, float]:
    p, q = source.align(target, fill_value=0)
    p = p.to_numpy(dtype=float) / p.sum()
    q = q.to_numpy(dtype=float) / q.sum()
    # Common probability smoothing keeps PSI finite for novel categories.
    p = (p + 1e-6) / (p.sum() + 1e-6 * len(p))
    q = (q + 1e-6) / (q.sum() + 1e-6 * len(q))
    return float(jensenshannon(p, q, base=2) ** 2), float(np.dot(q - p, np.log(q / p)))


def mmd(source: np.ndarray, target: np.ndarray, sw: np.ndarray, tw: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    a = source[rng.choice(len(source), size=160, replace=True, p=sw / sw.sum())]
    b = target[rng.choice(len(target), size=160, replace=True, p=tw / tw.sum())]
    aa = cdist(a, a, "sqeuclidean")
    ab = cdist(a, b, "sqeuclidean")
    bb = cdist(b, b, "sqeuclidean")
    distances = aa[aa > 0]
    scale = np.median(distances) if len(distances) else 1.0
    return float(np.exp(-aa / scale).mean() + np.exp(-bb / scale).mean() - 2 * np.exp(-ab / scale).mean())


def describe_shift(
    source: pd.DataFrame, target: pd.DataFrame, features: list[str],
    sw: np.ndarray, tw: np.ndarray, xs: np.ndarray, xt: np.ndarray, seed: int,
) -> tuple[dict[str, float], list[dict]]:
    rows = []
    for feature in [*features, "SEX", "RAC1P"]:
        left, right = source[feature], target[feature]
        kind = "continuous" if feature in NUMERICAL else "categorical"
        js, psi = divergences(distribution(left, sw, kind, left), distribution(right, tw, kind, left))
        rows.append({"feature": feature, "js": js, "psi": psi})
    model_features = [row for row in rows if row["feature"] in features]
    if source is target and np.array_equal(sw, tw):
        kernel_distance = 0.0
    else:
        kernel_distance = mmd(xs, xt, sw, tw, seed)
    summary = {
        "mean_js": np.mean([r["js"] for r in model_features]),
        "max_js": max(r["js"] for r in model_features),
        "mean_psi": np.mean([r["psi"] for r in model_features]),
        "age_wasserstein": wasserstein_distance(source["AGEP"], target["AGEP"], sw, tw),
        "group_js": next(r["js"] for r in rows if r["feature"] == "SEX"),
        "mmd_squared": kernel_distance,
    }
    return summary, rows


def decision_drift(gs, gt, ps, pt, sw, tw) -> dict[str, float]:
    def group_gap(groups, decisions, weights):
        return abs(np.average(decisions[groups == "1"], weights=weights[groups == "1"])
                   - np.average(decisions[groups == "2"], weights=weights[groups == "2"]))

    js, _ = divergences(
        distribution(pd.Series(ps), sw, "continuous", pd.Series(ps)),
        distribution(pd.Series(pt), tw, "continuous", pd.Series(ps)),
    )
    return {
        "decision_js": js,
        "decision_rate_change": np.average(pt, weights=tw) - np.average(ps, weights=sw),
        "decision_group_gap_change": group_gap(gt, pt, tw) - group_gap(gs, ps, sw),
    }
