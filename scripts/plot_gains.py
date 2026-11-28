"""Slide 9: what actually moved the model.

Three interventions, all measured on grouped 5-fold CV within the training
matches. Writes figures/what_moved_the_model.png.
"""

import matplotlib.pyplot as plt

PITCH, GREY, INK = "#1a7431", "#b8b8b8", "#1b2021"

labels = ["Input representation\n(counts → blobs, σ=1.6)",
          "Seed ensembling\n(5 seeds averaged)",
          "Architecture search\n(5 configurations)"]
gains = [1.37, 0.27, 0.12]
colors = [PITCH, GREY, GREY]

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(range(len(labels)), gains, color=colors, height=0.6)

for i, g in enumerate(gains):
    ax.text(g + 0.04, i, f"+{g:.2f}%", va="center", fontsize=11,
            fontweight="bold", color=INK)

ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=9.5)
ax.invert_yaxis()
ax.set_xlim(0, 1.75)
ax.set_xlabel("Cross-validated log-loss improvement")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("What actually moved the model",
             loc="left", fontweight="bold", fontsize=13)
fig.text(0.01, -0.06,
         "All measured on grouped 5-fold CV within the training matches, "
         "architecture held fixed while the input varied and vice versa.",
         fontsize=7.5, color="#444444")

fig.tight_layout()
fig.savefig("figures/what_moved_the_model.png", dpi=220,
            bbox_inches="tight", facecolor="white")
plt.show()