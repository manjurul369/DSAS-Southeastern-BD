"""Part B, step 4 - Fig. S1: schematic of the leakage-free rolling-origin evaluation design.

Outputs: results/forecasting/04_design_schematic/FigS1_rolling_origin_design (.png 300 dpi, .pdf)

Run from the repository root:  python src/forecasting/b4_fig_s1_design.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FORECAST_OUT, ensure  # noqa: E402

OUT = ensure(FORECAST_OUT / "04_design_schematic")

EP = list(range(1990, 2030, 5))
FOLDS = {5: [2005, 2010, 2015, 2020], 10: [2005, 2010, 2015], 20: [2000, 2005]}
C = {"hist": "#8fb8de", "train": "#2a78d6", "origin": "#1b1b1b", "dev": "#f2a541", "test": "#d1495b", "unused": "#e6e6e6"}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
for ax, (H, origins) in zip(axes, FOLDS.items()):
    for row, o in enumerate(origins):
        y = len(origins) - row
        tgt = o + H
        for e in EP:
            if e <= o:
                col = C["hist"]
            elif e == tgt:
                col = C["test"] if tgt == 2025 else C["dev"]
            else:
                col = C["unused"]
            ax.add_patch(plt.Rectangle((e - 2, y - 0.32), 4, 0.64, color=col, ec="white", lw=1))
        # target years of the 5-yr training pairs (2000 ... origin); the 5-yr model is applied directly
        # at H = 5 and recursively at H = 10 and 20
        ax.plot([2000 - 1.8, o + 1.8], [y + 0.45, y + 0.45], color=C["train"], lw=2.6, solid_capstyle="butt")
        ax.plot([o + 2.5, o + 2.5], [y - 0.45, y + 0.45], color=C["origin"], lw=1.6, ls="--")
        ax.text(1986.2, y, f"origin {o}\n→ target {tgt}", ha="right", va="center", fontsize=8)
    ax.set_xlim(1986.5, 2028)
    ax.set_ylim(0.3, len(origins) + 0.9)
    ax.set_xticks(EP)
    ax.set_xticklabels(EP, rotation=45, fontsize=8)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"({'abc'[list(FOLDS).index(H)]}) {H}-year horizon", loc="left", fontsize=10, fontweight="bold")
    ax.text(2027.5, 0.35, "recursive 4 × 5-yr" if H == 20 else ("recursive 2 × 5-yr / direct 10-yr" if H == 10 else "direct 5-yr"),
            ha="right", va="bottom", fontsize=7.5, style="italic", color="#444")
handles = [Patch(color=C["hist"], label="Shorelines available at origin (inputs)"),
           Patch(color=C["dev"], label="Development target (model selection)"),
           Patch(color=C["test"], label="Held-out 2025 target (reported once)"),
           Patch(color=C["unused"], label="Not used (after origin)"),
           plt.Line2D([], [], color=C["train"], lw=2.2, label="Target years of 5-yr training pairs (2000 ≤ year ≤ origin)"),
           plt.Line2D([], [], color=C["origin"], lw=1.6, ls="--", label="Forecast origin")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0.06, 0.12, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS1_rolling_origin_design.{ext}", dpi=300, bbox_inches="tight")
print("Fig. S1 written to", OUT)
