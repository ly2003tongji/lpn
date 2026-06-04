#!/usr/bin/env python3
"""
plot_fig5.py
Grouped bar chart: PCS, GS, Pixel AUROC across baselines (MVTec AD).
Corresponds to Figure "fig:metric-summary" (fig5) in the paper.
Data source: Table main-results + Table contextual-results.
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import os

# ── Data ────────────────────────────────────────────────────────
methods   = ["WinCLIP", "AnomalyCLIP", "MTL-Naive", "AnomalyGPT", "EIAD", "Ours"]
PCS       = np.array([0.54, 0.59, 0.60, 0.63, 0.68, 0.93])
GS        = np.array([0.47, 0.53, 0.62, 0.58, 0.64, 0.78])
PixAUROC  = np.array([85.1, 90.7, 95.8, 85.6, 95.4, 97.5]) / 100  # normalise to [0,1]

data = np.column_stack([PCS, GS, PixAUROC])  # (6, 3)
metric_names = ["PCS", "GS", "Pixel AUROC (/100)"]

n_methods = len(methods)
n_metrics = 3

# ── Colours (ACM-friendly) ──────────────────────────────────────
colors = [
    (0.220, 0.557, 0.675),  # PCS  – teal
    (0.467, 0.675, 0.400),  # GS   – green
    (0.600, 0.600, 0.680),  # Pixel AUROC – gray-blue
]

# ── Figure ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.08, 3.15))  # ~18 cm × 8 cm
fig.patch.set_facecolor("white")

bar_width = 0.22
x_base = np.arange(n_methods)
offsets = np.array([-bar_width, 0, bar_width])

bars_handles = []
for m in range(n_metrics):
    x_pos = x_base + offsets[m]
    h = ax.bar(
        x_pos, data[:, m], bar_width,
        color=colors[m],
        edgecolor=(0.25, 0.25, 0.25),
        linewidth=0.6,
        zorder=3,
    )
    bars_handles.append(h)

    # Value labels on top
    for k in range(n_methods):
        val = data[k, m]
        txt = f"{val*100:.1f}" if m == 2 else f"{val:.2f}"
        ax.text(
            x_pos[k], val + 0.015, txt,
            ha="center", va="bottom",
            fontsize=5.5, fontfamily="sans-serif",
            color=(0.15, 0.15, 0.15),
        )

# ── Highlight "Ours" ───────────────────────────────────────────
ours_idx = n_methods - 1
xl = ours_idx + offsets[0] - bar_width / 2 - 0.06
xr = ours_idx + offsets[-1] + bar_width / 2 + 0.06
rect = plt.Rectangle(
    (xl, 0), xr - xl, 1.08,
    facecolor=(0.93, 0.96, 1.0),
    edgecolor=(0.55, 0.70, 0.85),
    linewidth=0.8, linestyle="--",
    alpha=0.45, zorder=1,
)
ax.add_patch(rect)

# ── Dashed separator: zero-shot | matched baselines ────────────
sep_x = 1.5  # between AnomalyCLIP (idx=1) and MTL-Naive (idx=2)
ax.axvline(sep_x, ymin=0, ymax=0.92, color=(0.55, 0.55, 0.55),
           linewidth=0.8, linestyle=":", zorder=2)
# Group labels just below the top of the tallest bar in each group
ax.text(0.5, 1.03, "Zero-shot", ha="center", fontsize=6,
        fontstyle="italic", color=(0.45, 0.45, 0.45), transform=ax.transData)
ax.text(3.0, 1.03, "Matched baselines", ha="center", fontsize=6,
        fontstyle="italic", color=(0.45, 0.45, 0.45), transform=ax.transData)

# ── Axes formatting ─────────────────────────────────────────────
ax.set_xticks(x_base)
ax.set_xticklabels(methods, fontsize=7.5, fontfamily="sans-serif")
ax.set_xlim(-0.6, n_methods - 0.3)
ax.set_ylim(0, 1.13)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel("Score", fontsize=9, fontfamily="sans-serif")
ax.tick_params(axis="both", which="major", labelsize=7.5, direction="out")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(0.6)
ax.spines["bottom"].set_linewidth(0.6)

# Legend — outside the axes, above the plot
ax.legend(
    [h[0] for h in bars_handles], metric_names,
    loc="lower center", fontsize=6.5,
    frameon=False, ncol=3,
    bbox_to_anchor=(0.5, 1.02),
)

plt.tight_layout(pad=0.4)

# ── Export ──────────────────────────────────────────────────────
out_dir = "/Users/hb40355/Desktop/acm-mm/paper"
fig.savefig(os.path.join(out_dir, "fig5.png"), dpi=600, bbox_inches="tight",
            facecolor="white", pad_inches=0.02)
fig.savefig(os.path.join(out_dir, "fig5.pdf"), bbox_inches="tight",
            facecolor="white", pad_inches=0.02)

print("Exported fig5.png (600 dpi) and fig5.pdf (vector).")
print("Pixel AUROC displayed as /100 on y-axis; original values as bar labels.")
