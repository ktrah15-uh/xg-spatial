import matplotlib.pyplot as plt

# Measured by walking every 360 match.
N_MATCHES_360 = 426
N_MATCHES_USED = 417
N_SHOTS_TOTAL = 11033
N_SHOTS_FRAMED = 10483
N_SHOTS_FINAL = 10233

stages = ["Shots in 360 matches", "With a freeze frame", "After removing penalties"]
counts = [N_SHOTS_TOTAL, N_SHOTS_FRAMED, N_SHOTS_FINAL]
dropped = [0, N_SHOTS_TOTAL - N_SHOTS_FRAMED, N_SHOTS_FRAMED - N_SHOTS_FINAL]
notes = [None, "no freeze frame", "penalties"]
cumulative_dropped = [N_SHOTS_TOTAL - c for c in counts]

fig, ax = plt.subplots(figsize=(8, 3))
y = range(len(stages))

# Green: what survives. Grey: what this stage removed, stacked on the end.
ax.barh(y, counts, color="#1a7431", height=0.6)
ax.barh(y, cumulative_dropped, left=counts, color="#b8b8b8", height=0.6)

step_dropped = [0, N_SHOTS_TOTAL - N_SHOTS_FRAMED, N_SHOTS_FRAMED - N_SHOTS_FINAL]

for i in y:
    ax.text(counts[i] / 2, i, f"{counts[i]:,}", va="center", ha="center",
            color="white", fontsize=9, fontweight="bold")
    if notes[i]:
        pct = 100 * step_dropped[i] / N_SHOTS_TOTAL
        ax.text(N_SHOTS_TOTAL + 200, i, f"−{step_dropped[i]:,} {notes[i]} ({pct:.1f}%)",
                va="center", fontsize=8, color="#1b2021")

ax.set_yticks(y)
ax.set_yticklabels(stages)
ax.invert_yaxis()          # first stage at the top
ax.set_xlim(0, 13500)      # room for the right-hand notes
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlabel("Shots")
ax.set_title("Shot filtering", fontsize=11, loc="left", fontweight="bold")

# Reserve space at the bottom so the footnote has somewhere to live.
fig.subplots_adjust(bottom=0.34, left=0.22, right=0.86, top=0.88)

fig.text(0.02, 0.04,
         f"{N_MATCHES_USED} of {N_MATCHES_360} matches with 360 data contributed shots: "
         "1 file is corrupt in the\npublic release, 8 have freeze frames that match no shot events.",
         fontsize=7.5, color="#444444")

fig.savefig("figures/data_funnel.png", dpi=220, facecolor="white")
plt.show()