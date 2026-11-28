"""Slide 3: the input encoding and the network.

Two panels: a freeze frame as four stacked channel grids, and the CNN that
consumes them. No data needed -- positions are illustrative.
Writes figures/encoding_channels_cnn.png.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches

GREEN, ATT, DEF, GK = "#2d6a4f", "#1f6feb", "#d1495b", "#f0a202"

fig = plt.figure(figsize=(9.5, 3.4), dpi=220)
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.22)

ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("Each freeze frame becomes a 4-channel grid",
             fontsize=10, pad=8, loc="left", fontweight="bold")

names = ["goalkeeper", "opponents", "teammates", "shooter"]
cols = [GK, DEF, ATT, ATT]
pts = [[(0.70, 0.52)],
       [(0.58, 0.40), (0.62, 0.55), (0.50, 0.30), (0.66, 0.46)],
       [(0.42, 0.58), (0.55, 0.70), (0.33, 0.38)],
       [(0.46, 0.44)]]

for k in range(4):
    ox, oy = 0.5 + k * 1.05, 6.1 - k * 1.45
    w, h = 5.6, 3.5
    ax.add_patch(patches.Rectangle((ox, oy), w, h, fc="white", ec="#8d99ae",
                                   lw=0.9, zorder=3 + k))
    for i in range(1, 8):
        ax.plot([ox + i*w/8, ox + i*w/8], [oy, oy+h], lw=0.3,
                color="#dee2e6", zorder=3.5 + k)
    for j in range(1, 6):
        ax.plot([ox, ox+w], [oy + j*h/6, oy + j*h/6], lw=0.3,
                color="#dee2e6", zorder=3.5 + k)
    for px, py in pts[k]:
        ci, cj = min(7, int(px*8)), min(5, int(py*6))
        ax.add_patch(patches.Rectangle((ox + ci*w/8, oy + cj*h/6), w/8, h/6,
                                       fc=cols[k], alpha=0.85, ec="none",
                                       zorder=3.7 + k))
    ax.text(ox + w + 0.15, oy + h - 0.3, names[k], fontsize=8,
            color="#343a40", zorder=9)

ax2 = fig.add_subplot(gs[0, 1])
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
ax2.set_title("A small CNN predicts xG", fontsize=10, pad=8,
              loc="left", fontweight="bold")

for label, y in [("Conv + ReLU → MaxPool", 7.5),
                 ("Conv + ReLU → MaxPool", 5.7),
                 ("Flatten + tabular features", 3.9)]:
    ax2.add_patch(patches.FancyBboxPatch((0.6, y), 8.6, 1.3,
                  boxstyle="round,pad=0.06", fc="#e9ecef", ec="#495057", lw=0.8))
    ax2.text(4.9, y + 0.65, label, ha="center", va="center", fontsize=8)
    ax2.annotate("", xy=(4.9, y - 0.1), xytext=(4.9, y - 0.5),
                 arrowprops=dict(arrowstyle="<-", lw=0.9, color="#495057"))

ax2.add_patch(patches.FancyBboxPatch((0.6, 2.0), 8.6, 1.3,
              boxstyle="round,pad=0.06", fc=GREEN, ec=GREEN))
ax2.text(4.9, 2.65, "Sigmoid  →  xG", ha="center", va="center",
         fontsize=9.5, color="white", fontweight="bold")
ax2.text(4.9, 1.2, "binary cross-entropy on goal / no goal",
         ha="center", va="center", fontsize=7.5, color="#495057", style="italic")

fig.savefig("figures/encoding_channels_cnn.png",
            bbox_inches="tight", facecolor="white")
plt.show()