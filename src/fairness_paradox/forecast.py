"""Domain-level prediction of EO degradation with label-free target inputs."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .shift import PREDICTORS

BASELINE = "logistic/erm"


def forecast(features: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()
    real = features[features.protocol.isin(["geographic", "temporal"]) & (features.method == BASELINE)]
    keys = ["task", "domain", "protocol", "role"]
    data = real.groupby(keys, as_index=False)[list(PREDICTORS)].mean()
    labels = outcomes[outcomes.method == BASELINE].groupby(keys, as_index=False)["delta_eo"].mean()
    data = data.merge(labels, on=keys, how="left", validate="one_to_one")
    data = data.dropna(subset=list(PREDICTORS))
    predictions = []
    for (task, protocol), frame in data.groupby(["task", "protocol"]):
        train = frame[frame.role == "exploratory"].dropna(subset=["delta_eo"]).reset_index(drop=True)
        test = frame[frame.role == "held_out"]
        if len(train) < 2:
            continue

        def evaluate_fold(reference, target, evaluation):
            # The target frame contributes only its observable feature columns.
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=10))
            estimator.fit(reference[list(PREDICTORS)], reference.delta_eo)
            predicted = estimator.predict(target[list(PREDICTORS)])
            baseline = reference.delta_eo.mean()
            for row, value in zip(target.itertuples(), predicted, strict=True):
                predictions.append(dict(
                    task=task, protocol=protocol, domain=row.domain, evaluation=evaluation,
                    n_training_domains=len(reference), observed=row.delta_eo, predicted=value,
                    baseline_prediction=baseline, absolute_error=abs(row.delta_eo - value),
                    baseline_absolute_error=abs(row.delta_eo - baseline),
                ))

        if protocol == "geographic" and len(train) >= 3:
            for fit, check in LeaveOneGroupOut().split(train, groups=train.domain):
                evaluate_fold(train.iloc[fit], train.iloc[check], "leave_one_state_out")
        if not test.empty:
            if protocol == "temporal" and train.domain.max() >= test.domain.min():
                raise ValueError("Temporal forecasts require development domains older than all held-out domains.")
            evaluate_fold(train, test, "held_out")
    return pd.DataFrame(predictions)
