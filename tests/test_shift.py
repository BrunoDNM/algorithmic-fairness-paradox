import numpy as np
import pandas as pd
import pytest

from fairness_paradox.forecast import forecast
from fairness_paradox.metrics import evaluate
from fairness_paradox.safr import PERFORMANCE_BUDGET, THRESHOLDS, optimize_mixture
from fairness_paradox.shift import PREDICTORS, describe_shift, synthetic_worlds, tilt


def sample():
    rng = np.random.default_rng(37)
    n = 400
    return pd.DataFrame({"AGEP": rng.normal(40, 15, n), "SEX": np.repeat(["1", "2"], n // 2),
                         "RAC1P": rng.choice(["1", "2"], n), "PWGTP": rng.integers(5, 80, n),
                         "label": rng.integers(2, size=n)})


def test_group_mass_changes_do_not_change_eo():
    frame = sample()
    q = (frame.AGEP > 40).to_numpy(dtype=float)
    g, y, w = (frame[c].to_numpy() for c in ["SEX", "label", "PWGTP"])
    observed, _ = evaluate(y, q, None, g, w, 1)
    shifted, _ = evaluate(y, q, None, g,
                          w * tilt(frame, "composition", 2, 40, 15), 1)
    assert shifted["eo"] == pytest.approx(observed["eo"])
    assert shifted["prevalence"] != pytest.approx(observed["prevalence"])


def test_conditional_shift_is_invisible_to_unlabeled_statistics():
    source = sample()
    target = source.copy()
    x = source[["AGEP"]].to_numpy()
    worlds = synthetic_worlds(source, target, x, x, (2.0,), 5)
    world = next(item for item in worlds if item.mechanism == "conditional")
    assert (world.labels != world.reference_labels).sum() > 50
    target["label"] = world.labels
    values, _ = describe_shift(source, source, ["AGEP"], world.weight, world.weight, x, x, 5)
    assert all(abs(v) < 1e-15 for v in values.values())


def test_forecast_predictions_ignore_heldout_labels():
    keys = [dict(task="ACSIncome", domain=k, protocol="geographic", role=role)
            for k, role in [("MI", "exploratory"), ("NY", "exploratory"),
                            ("TX", "exploratory"), ("PA", "held_out")]]
    x = pd.DataFrame([{**key, "method": "logistic/erm", **dict.fromkeys(PREDICTORS, idx / 10)}
                      for idx, key in enumerate(keys)])
    y = pd.DataFrame([{**key, "method": "logistic/erm", "delta_eo": idx / 10}
                      for idx, key in enumerate(keys)])
    before = forecast(x, y)
    y.loc[y.role == "held_out", "delta_eo"] = np.nan
    after = forecast(x, y)
    pd.testing.assert_series_equal(before.predicted, after.predicted)
    assert after.loc[after.evaluation == "held_out", "observed"].isna().all()


@pytest.mark.parametrize("method", ["safr", "safr_stationary", "safr_uniform"])
def test_mixture_is_feasible_across_its_scenarios(method):
    frame = sample()
    y = frame.label.to_numpy()
    g = frame.SEX.to_numpy()
    rng = np.random.default_rng(15)
    score = np.clip(0.25 + 0.43 * y + 0.15 * rng.normal(size=len(y)), 0, 1)
    scenarios = np.vstack([np.ones(len(y)), tilt(frame, "subgroup_covariate", 1, 40, 15)])
    mix = optimize_mixture(score, y, g, scenarios, method)
    assert mix.sum() == pytest.approx(1)
    assert (mix >= 0).all()
    q = (score[:, None] >= THRESHOLDS) @ mix
    for w in scenarios[:1] if method == "safr_stationary" else scenarios:
        old, _ = evaluate(y, (score >= 0.5).astype(float), None, g, w, 1)
        new, _ = evaluate(y, q, None, g, w, 1)
        assert new["balanced_accuracy"] >= old["balanced_accuracy"] - PERFORMANCE_BUDGET - 1e-9
