"""Metrics shared by every model, so all four are scored the same way.

Everything takes plain arrays: y (0/1 labels) and p (predicted probability
of a goal). It doesn't care which model made p.

Headline metrics, from the proposal:
    log loss      lower is better; the primary metric
    Brier score   lower is better
    ECE           expected calibration error, lower is better
AUC is reported too but it ignores calibration, so it never decides anything.

Prediction files: every model writes results/preds_<name>.csv with columns
    row, match_id, split, p
where row is the index into shots.npz / meta.json. scripts.compare reads
every preds_*.csv it finds, so a new model only has to write that file.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-7


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-count bins.

    Shots are sorted by p and cut into n_bins groups of equal size. Within
    each group we compare the mean predicted xG with the actual goal rate,
    and ECE is the size-weighted mean of the absolute gaps.

    Equal-count rather than equal-width bins: most shots have xG below 0.1,
    so equal-width bins would put the bulk of the data in one bin and leave
    the high-xG bins nearly empty. Keep n_bins the same for every model.
    """
    table = reliability_table(y, p, n_bins)
    return float(np.sum(table["n"] * (table["mean_p"] - table["goal_rate"]).abs()) / table["n"].sum())


def reliability_table(y, p, n_bins=10):
    """Per-bin mean prediction, observed goal rate and count (equal-count bins).

    Bin edges are quantiles of p, so tied predictions always share a bin.
    (Splitting a run of ties by position would sort them by label order and
    invent a calibration error that isn't there.) With heavy ties a bin can
    hold more than its share, and empty bins are dropped.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    bin_id = np.searchsorted(edges, p, side="left")
    rows = [{"n": int(m.sum()), "mean_p": p[m].mean(), "goal_rate": y[m].mean()}
            for m in (bin_id == b for b in range(n_bins)) if m.any()]
    return pd.DataFrame(rows)


def scores(y, p):
    """All headline metrics for one model on one set of shots."""
    y = np.asarray(y)
    p = _clip(p)
    return {
        "n": int(len(y)),
        "goals": int(y.sum()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
        "auc": float(roc_auc_score(y, p)),
        "mean_xg": float(p.mean()),
        "goal_rate": float(y.mean()),
    }


def paired_bootstrap(y, p_ref, p_new, groups, n_boot=2000, seed=4337):
    """How confident are we that p_new beats p_ref on log loss?

    Resamples whole matches with replacement (shots in one match aren't
    independent, and the split is by match), scores both models on the same
    resample, and returns the relative log-loss reduction
        1 - logloss(p_new) / logloss(p_ref)
    as a point estimate with a 95% interval. Positive means p_new is better.
    The proposal's success bar is a reduction of at least 0.03.
    """
    y = np.asarray(y, dtype=float)
    ll_ref = -(y * np.log(_clip(p_ref)) + (1 - y) * np.log(1 - _clip(p_ref)))
    ll_new = -(y * np.log(_clip(p_new)) + (1 - y) * np.log(1 - _clip(p_new)))

    # Per-match sums, so each bootstrap draw is a cheap weighted sum.
    df = pd.DataFrame({"g": np.asarray(groups), "ref": ll_ref, "new": ll_new})
    per_match = df.groupby("g").agg(ref=("ref", "sum"), new=("new", "sum"))
    ref, new = per_match["ref"].to_numpy(), per_match["new"].to_numpy()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ref), size=(n_boot, len(ref)))
    rel = 1 - new[idx].sum(axis=1) / ref[idx].sum(axis=1)
    lo, hi = np.percentile(rel, [2.5, 97.5])
    return {
        "rel_reduction": float(1 - new.sum() / ref.sum()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_new_worse": float(np.mean(rel <= 0)),
    }


def plot_reliability(ax, y, p, label, n_bins=10, **kwargs):
    """Draw one model's reliability curve on ax (mean xG vs goal rate)."""
    t = reliability_table(y, p, n_bins)
    ax.plot(t["mean_p"], t["goal_rate"], marker="o", markersize=4, label=label, **kwargs)


def write_predictions(path, rows, meta, split_labels, p):
    """Save predictions in the shared format that scripts.compare reads."""
    rows = np.asarray(rows)
    pd.DataFrame({
        "row": rows,
        "match_id": [meta[i]["match_id"] for i in rows],
        "split": np.asarray(split_labels),
        "p": np.asarray(p, dtype=float),
    }).to_csv(path, index=False)
