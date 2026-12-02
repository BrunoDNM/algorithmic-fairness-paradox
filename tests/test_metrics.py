import numpy as np
import pytest

from fairness_paradox.metrics import INTERVAL_METRICS, evaluate
from fairness_paradox.stats import holm, limits, metric_draws, survey_se


def test_probabilistic_confusion_and_score_calibration():
    y = np.array([0, 1, 0, 1])
    g = np.array(["1", "1", "2", "2"])
    q = np.array([0.1, 0.8, 0.3, 0.5])
    w = np.ones(4)
    result, rows = evaluate(y, q, q, g, w, 1)
    assert result["eopp"] == pytest.approx(0.3)
    assert result["eo"] == pytest.approx(0.3)
    assert result["dp"] == pytest.approx(0.05)
    assert result["worst_error"] == pytest.approx(0.4)
    assert result["accuracy"] == pytest.approx(0.725)
    assert rows[0]["ece"] == pytest.approx(0.15)
    assert rows[0]["tp"] == pytest.approx(0.8)
    unavailable, cells = evaluate(y, q, None, g, w, 2)
    assert np.isnan(unavailable["eo"])
    assert np.isnan(unavailable["brier"])
    assert cells[0]["unstable"]


def test_bootstrap_aggregates_match_direct_household_resampling():
    rng = np.random.default_rng(47)
    household = np.repeat(np.arange(50), 3)
    y = rng.integers(2, size=len(household))
    q = rng.random(len(y))
    g = rng.choice(["1", "2"], size=len(y))
    w = rng.uniform(1, 10, size=len(y))
    n = 70
    simulated = metric_draws(y, q, g, w, household, 15, n, 113)
    sampling = np.random.default_rng(113)
    direct = []
    for _ in range(n):
        counts = np.bincount(sampling.integers(50, size=50), minlength=50)
        ref, _ = evaluate(y, q, None, g, w * counts[household], 15, details=False)
        direct.append([ref[m] for m in INTERVAL_METRICS])
    np.testing.assert_allclose(simulated, direct, equal_nan=True, atol=1e-13)


def test_acs_replicates_match_direct_estimation():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 80)
    g = np.repeat(["1", "2"], 80)
    q = rng.random(len(y))
    weights = rng.integers(2, 10, size=len(y))
    reps = rng.integers(0, 15, size=(len(y), 80))
    point, _ = evaluate(y, q, None, g, weights, 5, details=False)
    se = survey_se(y, q, g, reps, 5, point)
    expected = [evaluate(y, q, None, g, r, 5, details=False)[0] for r in reps.T]
    for metric in INTERVAL_METRICS:
        variance = 4 / 80 * sum((row[metric] - point[metric]) ** 2 for row in expected)
        assert se[metric] == pytest.approx(np.sqrt(variance))


def test_holm_and_invalid_intervals():
    np.testing.assert_allclose(holm([0.01, 0.05, 0.02]), [0.03, 0.05, 0.04])
    assert all(np.isnan(limits(np.array([1, 2, 3]))))
