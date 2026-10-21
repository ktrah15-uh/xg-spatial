"""Score every model on the same held-out shots and compare them.

Picks up every results/preds_<name>.csv (see src/evaluate.py for the format)
and adds two reference rows:
    constant    every shot gets the training goal rate. It knows nothing
                about the shot, so it is the floor every model must clear.
    statsbomb   StatsBomb's own xG from meta.json. A reference point, not a
                fair competitor: it is trained on far more data, which may
                include these very matches.

For each held-out group (test, laliga) it reports log loss, Brier, ECE and
AUC, then two comparisons:
    vs_const    log-loss reduction over the constant floor
    vs_logreg   log-loss reduction over the logistic regression, with a 95%
                match-level bootstrap interval (ci_low, ci_high) and p_worse,
                the share of bootstrap resamples in which the model did no
                better than the logistic regression
The proposal's success bar is vs_logreg of at least 3%.

Writes
    results/comparison.csv      one row per model per held-out group
    figures/reliability.png     calibration curves, one panel per group

Run: python -m scripts.compare
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_split
from src.evaluate import paired_bootstrap, plot_reliability, scores

REFERENCE = "logreg"
BENCHMARK = "statsbomb"
FLOOR = "constant"


def load_predictions(meta, y, train, test, laliga):
    """Dict of model name -> Series of p indexed by row. Checks row coverage."""
    expected = set(np.where(test | laliga)[0])
    # The floor uses the training rate only, like every other model.
    preds = {FLOOR: pd.Series(y[train].mean(), index=sorted(expected))}
    for path in sorted(Path("results").glob("preds_*.csv")):
        name = path.stem.removeprefix("preds_")
        df = pd.read_csv(path)
        rows = set(df["row"])
        if rows != expected:
            raise ValueError(f"{path} covers {len(rows)} rows, expected the "
                             f"{len(expected)} test + La Liga rows")
        for r, mid in zip(df["row"], df["match_id"]):
            if meta[r]["match_id"] != mid:
                raise ValueError(f"{path}: row {r} has match_id {mid}, meta says "
                                 f"{meta[r]['match_id']}. Was it built from a different dataset?")
        preds[name] = df.set_index("row")["p"]
    preds[BENCHMARK] = pd.Series({r: meta[r]["statsbomb_xg"] for r in sorted(expected)})
    return preds


def main():
    y = np.load("data/shots.npz")["y"].astype(int)
    with open("data/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    train, test, laliga = load_split(meta)
    groups = np.array([m["match_id"] for m in meta])
    preds = load_predictions(meta, y, train, test, laliga)

    if REFERENCE not in preds:
        raise SystemExit("results/preds_logreg.csv not found: run scripts.train_logreg first")

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharey=True, layout="constrained")
    for ax, (split_name, mask) in zip(axes, [("test", test), ("laliga", laliga)]):
        idx = np.where(mask)[0]
        p_ref = preds[REFERENCE].loc[idx].to_numpy()
        floor_ll = scores(y[idx], preds[FLOOR].loc[idx].to_numpy())["log_loss"]
        for name, p in preds.items():
            p = p.loc[idx].to_numpy()
            row = {"split": split_name, "model": name, **scores(y[idx], p)}
            row[f"vs_{FLOOR}"] = 1 - row["log_loss"] / floor_ll
            if name != REFERENCE:
                b = paired_bootstrap(y[idx], p_ref, p, groups[idx])
                row.update({f"vs_{REFERENCE}_{k}": v for k, v in b.items()})
            rows.append(row)
            # The floor is a single point (every shot gets the same value),
            # so it has no curve to draw.
            if name == FLOOR:
                continue
            style = {"linestyle": "--", "color": "0.45"} if name == BENCHMARK else {}
            plot_reliability(ax, y[idx], p, name, **style)

        ax.set_title(f"{split_name}: {mask.sum()} shots, {y[mask].sum()} goals")
        ax.set_xlabel("mean predicted xG (10 equal-count bins)")
        ax.grid(alpha=0.3)
    # Square axes sized to the largest plotted point, shared by both panels.
    top = max(max(line.get_xdata().max(), line.get_ydata().max())
              for ax in axes for line in ax.get_lines())
    top = min(1.0, np.ceil(top * 10) / 10 + 0.05)
    for ax in axes:
        ax.plot([0, top], [0, top], color="0.75", lw=1, zorder=0)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
    axes[0].set_ylabel("observed goal rate")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Calibration on held-out matches")
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/reliability.png", dpi=200, facecolor="white", bbox_inches="tight")

    table = pd.DataFrame(rows)
    table.to_csv("results/comparison.csv", index=False)

    # Short headers for the printout; comparison.csv keeps the full names.
    show = {
        "log_loss": "log_loss", "brier": "brier", "ece": "ece", "auc": "auc",
        f"vs_{FLOOR}": "vs_const",
        f"vs_{REFERENCE}_rel_reduction": f"vs_{REFERENCE}",
        f"vs_{REFERENCE}_ci_low": "ci_low",
        f"vs_{REFERENCE}_ci_high": "ci_high",
        f"vs_{REFERENCE}_p_new_worse": "p_worse",
    }
    pd.set_option("display.width", 160)
    for split_name in ["test", "laliga"]:
        t = (table[table.split == split_name].set_index("model")
             .sort_values("log_loss", ascending=False)[list(show)]
             .rename(columns=show))
        print(f"\n== {split_name} ==  (worst to best; vs_* are log-loss reductions)")
        print(t.round(4).to_string(na_rep="-"))
    print("\nwrote results/comparison.csv and figures/reliability.png")


if __name__ == "__main__":
    main()
