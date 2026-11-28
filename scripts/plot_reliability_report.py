"""Figure 4: reliability on the test split, three models.

A trimmed version of the reliability plot for the report: baseline,
hybrid, and StatsBomb's reference model, on one panel sized for a single
column. Labels come from shots.npz and StatsBomb's xG from meta.json,
since the prediction files carry only (row, match_id, split, p).

Run: python -m scripts.plot_reliability_report
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_BINS = 10
SPLIT = "test"

SERIES = [
    ("results/preds_logreg.csv",       "Logistic regression", "#8c8c8c", "-"),
    ("results/preds_hybrid_janya.csv", "Hybrid CNN",          "#1f4e79", "-"),
    (None,                             "StatsBomb xG",        "#c0392b", "--"),
]


def statsbomb_column(meta):
    """Find whatever meta.json calls StatsBomb's xG."""
    candidates = [k for k in meta[0] if "xg" in k.lower()]
    if not candidates:
        raise SystemExit("no xG-looking key in meta.json; keys: "
                         + ", ".join(meta[0]))
    if len(candidates) > 1:
        print(f"note: using '{candidates[0]}' from {candidates}")
    return candidates[0]


def bin_curve(y_true, p):
    """Mean predicted and observed rate over equal-count bins."""
    df = pd.DataFrame({"y": y_true, "p": p})
    df["bin"] = pd.qcut(df["p"], N_BINS, labels=False, duplicates="drop")
    g = df.groupby("bin", observed=True)
    return g["p"].mean().to_numpy(), g["y"].mean().to_numpy()


def main():
    y_all = np.load("data/shots.npz")["y"].astype(int)
    with open("data/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    sb_key = statsbomb_column(meta)

    fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=300)
    ax.plot([0, 0.65], [0, 0.65], color="0.75", linewidth=0.9, zorder=1)

    for path, label, colour, style in SERIES:
        if path is None:
            # StatsBomb: take the rows of whichever prediction file we have,
            # so every series is scored on exactly the same shots.
            ref = pd.read_csv(SERIES[0][0])
            ref = ref[ref["split"] == SPLIT]
            rows = ref["row"].to_numpy()
            p = np.array([meta[r][sb_key] for r in rows], dtype=float)
        else:
            df = pd.read_csv(path)
            df = df[df["split"] == SPLIT]
            rows = df["row"].to_numpy()
            p = df["p"].to_numpy()

        keep = ~np.isnan(p)
        mean_p, mean_y = bin_curve(y_all[rows][keep], p[keep])
        ax.plot(mean_p, mean_y, marker="o", markersize=3.2, linewidth=1.3,
                color=colour, linestyle=style, label=label, zorder=3)

    ax.set_xlabel(f"mean predicted xG ({N_BINS} equal-count bins)", fontsize=7.5)
    ax.set_ylabel("observed goal rate", fontsize=7.5)
    ax.tick_params(labelsize=6.5, width=0.6, length=2.5)
    ax.set_xlim(0, 0.52)
    ax.set_ylim(0, 0.52)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    fig.tight_layout(pad=0.3)

    Path("figures").mkdir(exist_ok=True)
    out = "figures/reliability_report.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()