"""Figure: CV log loss against blob width, with the counts control.

Shows that sigma = 1.6 is an interior optimum rather than an edge of
the search grid, which Table V only implies.

Run: python -m scripts.plot_sigma_sweep
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

summary = pd.read_csv("results/repr_cv_summary.csv")

# Keep the plain blob sweep: drop the clipped and tighter-crop variants.
blobs = summary[summary["variant"].str.match(r"^blobs s=[\d.]+$")].copy()
blobs["sigma"] = blobs["variant"].str.extract(r"s=([\d.]+)").astype(float)
blobs = blobs.sort_values("sigma")

control = float(summary.loc[summary["variant"] == "counts (control)", "cv_log_loss"].iloc[0])
best = blobs.loc[blobs["cv_log_loss"].idxmin()]

fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=200)
ax.axhline(control, linestyle="--", linewidth=1, color="0.45",
           label=f"counts control ({control:.5f})")
ax.plot(blobs["sigma"], blobs["cv_log_loss"], marker="o", markersize=4,
        linewidth=1.4, color="#1f4e79", label="Gaussian blobs")
ax.plot(best["sigma"], best["cv_log_loss"], marker="o", markersize=8,
        markerfacecolor="none", markeredgewidth=1.6, color="#c0392b")
ax.annotate(f"$\\sigma$ = {best['sigma']:g}\n{best['cv_log_loss']:.5f}",
            xy=(best["sigma"], best["cv_log_loss"]),
            xytext=(6, 10), textcoords="offset points", fontsize=7)

ax.set_xlabel("blob width $\\sigma$ (cells)")
ax.set_ylabel("mean CV log loss")
ax.legend(fontsize=7, frameon=False, loc="upper center")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

Path("figures").mkdir(exist_ok=True)
out = "figures/sigma_sweep.png"
fig.savefig(out, bbox_inches="tight")
print(f"wrote {out}")