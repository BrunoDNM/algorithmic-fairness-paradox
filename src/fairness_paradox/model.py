"""Train-only preprocessing and source-only mitigation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import NUMERICAL, SENSITIVE, TASKS


def columns(task: str) -> list[str]:
    return [col for col in TASKS[task].features if col not in SENSITIVE]


def normalize_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Use one missing value for CSV, in-memory and Parquet representations."""
    as_object = frame.astype(object)
    return as_object.where(as_object.notna(), np.nan)


def preprocess(train: pd.DataFrame, task: str) -> ColumnTransformer:
    features = columns(task)
    numeric = [col for col in features if col in NUMERICAL]
    categorical = [col for col in features if col not in NUMERICAL]
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
        ("categorical", make_pipeline(FunctionTransformer(normalize_missing,
                                                          feature_names_out="one-to-one"),
                                      SimpleImputer(strategy="constant", fill_value="missing"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                    min_frequency=5)), categorical),
    ])
    return transform.fit(train[features])


@dataclass
class DecisionModel:
    estimator: Any
    method: str

    def predict(self, x: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self.method == "threshold":
            return self.estimator._pmf_predict(x, sensitive_features=groups)[:, 1], None
        if self.method == "expgrad":
            return self.estimator._pmf_predict(x)[:, 1], None
        score = self.estimator.predict_proba(x)[:, 1]
        if self.method.startswith("safr"):
            return score, None
        return (score >= 0.5).astype(float), score


def make_estimator(model: str, seed: int, mlp_layers: tuple[int, ...]):
    if model == "logistic":
        return LogisticRegression(C=1.0, max_iter=350, random_state=seed)
    if model == "forest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_features="sqrt",
                                      random_state=seed, n_jobs=1)
    if model == "hist":
        return HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=23, random_state=seed)
    if model == "mlp":
        return MLPClassifier(hidden_layer_sizes=mlp_layers, max_iter=150, early_stopping=True,
                             random_state=seed)
    raise ValueError(f"Unknown model {model}")


def reweight(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    weights = np.ones(len(y))
    for group in np.unique(groups):
        in_group = groups == group
        for label in (0, 1):
            cell = in_group & (y == label)
            if not cell.any():
                raise ValueError(f"Missing reweighting cell {group}/{label}")
            weights[cell] = in_group.mean() * (y == label).mean() / cell.mean()
    return weights


def fit_group_dro(estimator, x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Exponentiated ascent over group weights, using a weighted ERM oracle."""
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    q = np.full(len(unique), 1 / len(unique))
    average = np.zeros_like(q)
    for _ in range(24):
        estimator.fit(x, y, sample_weight=q[inverse] * len(y) / counts[inverse])
        scores = np.clip(estimator.predict_proba(x)[:, 1], 1e-10, 1 - 1e-10)
        loss = -np.where(y == 1, np.log(scores), np.log1p(-scores))
        average += q
        means = np.bincount(inverse, weights=loss) / counts
        q *= np.exp(1.0 * (means - means.max()))
        q /= q.sum()
    estimator.fit(x, y, sample_weight=(average / 24)[inverse] * len(y) / counts[inverse])
    return estimator


def fit_model(
    model: str, method: str, seed: int, mlp_layers: tuple[int, ...],
    x: np.ndarray, y: np.ndarray, groups: np.ndarray,
    calibration: tuple[np.ndarray, np.ndarray, np.ndarray],
    scenarios: np.ndarray | None = None,
) -> DecisionModel:
    estimator = make_estimator(model, seed, mlp_layers)
    if method == "erm":
        estimator.fit(x, y)
    elif method == "reweight":
        estimator.fit(x, y, sample_weight=reweight(y, groups))
    elif method == "group_dro":
        estimator = fit_group_dro(estimator, x, y, groups)
    elif method == "expgrad":
        estimator = ExponentiatedGradient(estimator, EqualizedOdds(difference_bound=0.01),
                                          eps=0.01, max_iter=35)
        estimator.fit(x, y, sensitive_features=groups)
    elif method == "threshold":
        estimator.fit(x, y)
        estimator = ThresholdOptimizer(estimator=estimator, prefit=True, constraints="equalized_odds",
                                       objective="balanced_accuracy_score", predict_method="predict_proba")
        x_cal, y_cal, g_cal = calibration
        estimator.fit(x_cal, y_cal, sensitive_features=g_cal)
    elif method in {"safr", "safr_uniform", "safr_stationary"}:
        from .safr import fit_safr
        estimator = fit_safr(x, y, scenarios, method, calibration)
    else:
        raise ValueError(f"Unknown mitigation {method}")
    return DecisionModel(estimator, method)
