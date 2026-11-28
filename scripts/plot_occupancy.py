"""Mean player occupancy per grid cell across all shots.

Shows the average defensive and attacking shape the CNN sees as input.
Writes figures/mean_occupancy.png.

Run: python -m scripts.plot_occupancy
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

d = np.load("data/shots.npz")
X = d["X"]

mean_occ = X.mean(axis=0)
print(mean_occ.shape)
print("per-channel totals:", mean_occ.sum(axis=(0, 1)))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))

extent = [55, 120, 80, 0]

def draw_box(ax, x0, x1, y0, y1, color="white", lw=1.0, alpha=0.8):
    ax.plot([y0, y0, y1, y1, y0],
            [x0, x1, x1, x0, x0],
            color=color, lw=lw, alpha=alpha)

for ax, ch, title in [(axes[0], 1, "Teammates"), 
                      (axes[1], 2, "Opponents")]:
    im = ax.imshow(mean_occ[:, :, ch].T, 
                   extent=[0, 80, 55, 120], 
                   origin="lower",
                   cmap="magma")

    draw_box(ax, 102, 120, 18, 62)
    draw_box(ax, 114, 120, 30, 50)
    ax.plot([36, 44], [120, 120], color="white", lw=2.5)

    ax.set_title(title)
    ax.set_xlabel("y (across pitch)")
    ax.set_ylabel("x (toward goal)")
    ax.set_ylim(80, 120)
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
    fig.colorbar(im, cax=cax)

fig.suptitle(f"Mean player occupancy per cell, {len(X):,} shots", fontsize=10)
fig.get_tight_layout()
fig.savefig("figures/mean_occupancy.png", dpi=220, bbox_inches="tight",
            facecolor="white")
plt.show()