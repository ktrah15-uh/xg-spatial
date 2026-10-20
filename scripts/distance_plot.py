"""Goal rate by shot distance, with the number of shots per bin.

Shows the empirical relationship our models are trying to capture, and how
much data sits behind each point. Writes figures/goal_rate_by_distance.png.

Run: python -m scripts.plot_distance
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import shot_distance

PITCH = "#1a7431"
GREY = "#b8b8b8"
MODEL = "#f4a259"
MIN_BIN = 25          # bins with fewer shots than this are too noisy to plot

meta = json.load(open("data/meta.json", encoding="utf-8"))
y = np.load("data/shots.npz")["y"]
dist = np.asarray(shot_distance([m["x"] for m in meta], [m["y"] for m in meta]))
assert len(dist) == len(y), "meta.json and shots.npz are out of sync"

preds = pd.read_csv("results/preds_logreg.csv")
rows = np.sort(preds["row"].to_numpy())

keep = np.zeros(len(y), dtype=bool)
keep[rows] = True
assert np.array_equal(rows, np.where(keep)[0])

dist = dist[keep]
y = y[keep]
p = preds.set_index("row").loc[rows, "p"].to_numpy()
print(f"{len(y)} held-out shots, {y.sum()} goals")

# Edges 0, 2, ..., 40. arange(0, 40, 2) would stop at 38 and lose the last bucket.
edges = np.arange(0, 42, 2)

# digitize: a value in [edges[i-1], edges[i]) lands in bin i, so the real
# bins are 1 .. len(edges)-1. Bin 0 is below the range, len(edges) is beyond it.
bin_id = np.digitize(dist, edges)

n_outside = np.sum((bin_id == 0) | (bin_id == len(edges)))
print(f"{n_outside} of {len(dist)} shots fall outside "
      f"{edges[0]}-{edges[-1]} units and are excluded")

centers, rates, counts, model_rates = [], [], [], []
n_sparse = 0
for b in range(1, len(edges)):
    mask = bin_id == b
    n = int(mask.sum())
    if n < MIN_BIN:
        n_sparse += n
        continue
    centers.append(dist[mask].mean())
    rates.append(y[mask].mean())
    counts.append(n)
    model_rates.append(p[mask].mean())

centers, rates, counts, model_rates = map(
    np.array, (centers, rates, counts, model_rates))
stderr = np.sqrt(rates * (1 - rates) / counts)      # binomial standard error
print(f"{n_sparse} shots sit in bins with fewer than {MIN_BIN} shots, not plotted")
for c, r, n in zip(centers, rates, counts):
    print(f"dist {c:5.1f}   rate {r:.3f}   n={n}")

fig, (ax, ax_n) = plt.subplots(
    2, 1, sharex=True, figsize=(7, 6), gridspec_kw={"height_ratios": [3, 1]}
)

ax.errorbar(centers, rates, yerr=stderr, marker="o", capsize=3,
            color=PITCH, label="Empirical goal rate")
ax.plot(centers, model_rates, marker="s", markersize=4, linestyle="--",
        color=MODEL, label="Logistic regression")
ax.set_ylabel("Goal rate")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
ax.set_title(f"Goal rate by shot distance ({len(y):,} held-out shots)",
             loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)

ax_n.bar(centers, counts, width=1.6, color=GREY)
ax_n.set_ylabel("Shots")
ax_n.set_xlabel("Distance to goal centre (StatsBomb units, pitch is 120 long)")
ax_n.set_xlim(0, 40)
ax_n.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("figures/goal_rate_by_distance.png", dpi=220,
            bbox_inches="tight", facecolor="white")
plt.show()