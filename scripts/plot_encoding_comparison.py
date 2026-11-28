"""Figure 2: the same freeze frame under both encodings.

Rasterizes one shot twice -- integer cell counts and normalized Gaussian
blobs at sigma = 1.6 -- and draws the opponent channel of each side by
side. Uses the shot shown in Figure 1 so the two figures pair up.

Goal at the top, matching the other figures.

Run: python -m scripts.plot_encoding_comparison
"""

import math
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

from src.data import load_shots
from src.raster import CH_OPPONENT, rasterize

MATCH = 3857292
TARGET = (101.0, 28.0)     # the Musiala shot from Fig. 1
SIGMA = 1.6


def pick_shot():
    """The shot nearest TARGET, so we don't depend on a list index."""
    best, best_d = None, float("inf")
    for shot, frame in load_shots(MATCH):
        sx, sy = shot["location"][:2]
        d = math.hypot(sx - TARGET[0], sy - TARGET[1])
        if d < best_d:
            best, best_d = (shot, frame), d
    if best is None:
        raise SystemExit(f"no shots found for match {MATCH}")
    return best


def main():
    shot, frame = pick_shot()
    counts = rasterize(shot, frame, sigma=0.0)
    blobs = rasterize(shot, frame, sigma=SIGMA)

    # Crop to the part of the grid with players in it, plus a margin.
    rows, cols = np.nonzero(counts[:, :, CH_OPPONENT])
    pad = 4
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, counts.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad + 1, counts.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), dpi=300)
    for ax, grid, title in [(axes[0], counts, "counts"),
                            (axes[1], blobs, f"blobs, $\\sigma$ = {SIGMA}")]:
        panel = grid[r0:r1, c0:c1, CH_OPPONENT]
        ax.imshow(panel.T, origin="lower", cmap="Blues",
                  vmin=0, vmax=panel.max(), aspect="equal",
                  interpolation="nearest")
        ax.set_title(title, fontsize=7.5, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)
            s.set_color("0.4")

    fig.tight_layout(pad=0.4)

    Path("figures").mkdir(exist_ok=True)
    out = "figures/encoding_comparison.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    sx, sy = shot["location"][:2]
    print(f"wrote {out}")
    print(f"shot: {shot['player']['name']} at ({sx:.0f}, {sy:.0f}), "
          f"{len(frame)} visible")
    print(f"opponent channel max: counts {counts[:, :, CH_OPPONENT].max():.3f}, "
          f"blobs {blobs[:, :, CH_OPPONENT].max():.3f}")


if __name__ == "__main__":
    main()