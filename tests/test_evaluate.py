import numpy as np

from src.evaluate import ece, paired_bootstrap, reliability_table, scores


def test_ece_zero_when_calibrated():
    y = np.array([1] * 10 + [0] * 90)
    p = np.full(100, 0.1)
    assert np.isclose(ece(y, p), 0)


def test_ece_catches_overconfidence():
    y = np.array([1] * 10 + [0] * 90)
    p = np.full(100, 0.3)
    assert np.isclose(ece(y, p), 0.2)


def test_ece_ignores_label_order_within_ties():
    # Same predictions, labels shuffled: ECE must not move.
    rng = np.random.default_rng(3)
    p = np.repeat([0.05, 0.1, 0.3, 0.6], 50)
    y = rng.binomial(1, p)
    perm = rng.permutation(len(p))
    sorted_by_label = np.lexsort((y, p))
    assert np.isclose(ece(y[perm], p[perm]), ece(y[sorted_by_label], p[sorted_by_label]))


def test_reliability_bins_are_equal_count():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 9, size=1000)
    y = rng.binomial(1, p)
    t = reliability_table(y, p, n_bins=10)
    assert t["n"].tolist() == [100] * 10
    assert t["mean_p"].is_monotonic_increasing


def test_scores_log_loss_matches_formula():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.8, 0.1, 0.3, 0.6])
    expected = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.isclose(scores(y, p)["log_loss"], expected)


def test_bootstrap_identical_models_is_zero():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.5, 400)
    y = rng.binomial(1, p)
    groups = np.repeat(np.arange(40), 10)
    b = paired_bootstrap(y, p, p, groups, n_boot=200)
    assert b["rel_reduction"] == 0 and b["ci_low"] == 0 and b["ci_high"] == 0


def test_bootstrap_detects_better_model():
    rng = np.random.default_rng(2)
    true_p = rng.uniform(0.02, 0.6, 2000)
    y = rng.binomial(1, true_p)
    groups = np.repeat(np.arange(100), 20)
    flat = np.full(2000, y.mean())  # knows only the base rate
    b = paired_bootstrap(y, flat, true_p, groups, n_boot=500)
    assert b["ci_low"] > 0 and b["p_new_worse"] == 0
