# -*- coding: utf-8 -*-
"""Manuscript figure: Yu River stage-area curve at Hengzhou, peak scenario.

Figure contract
---------------
Core conclusion: the 6 July 2026 peak stage of 56.0 m puts 118.7 km2 of new
inundation on the Yu River floodplain, 4.4 times the 16 July observation.
Evidence role: single quantitative panel, discovery + validation of the
peak scenario; the observation is shown only as a reference level.
Archetype: quantitative grid (single panel).
Backend: Python (matplotlib) only.
Export: Nature single column 89 mm, 7 pt body, editable text, PDF/SVG/TIFF.
"""
import json
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(os.path.dirname(HERE), "experiments", "results")
FIG_DIR = os.path.join(ROOT, "figures")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

d = json.load(open(os.path.join(RESULTS, "e19_q3_peak_scenario.json"), encoding="utf-8"))
stage = np.array(d["stage_area_curve"]["stage_m"])
area = np.array(d["stage_area_curve"]["area_km2"])
peak = d["peak"]
WARN, PEAK = d["meta"]["warning_stage_m"], d["meta"]["peak_stage_m"]
OBS = 26.90

NAVY, RED, GREY = "#1f3f66", "#b01818", "#8a8a8a"

fig, ax = plt.subplots(figsize=(3.92, 2.08))
ax.plot(stage, area, lw=1.3, color=NAVY, solid_capstyle="round", zorder=3)
ax.fill_betweenx([0, 140], PEAK - 0.5, PEAK + 0.5, color=RED, alpha=0.10, lw=0, zorder=1)
ax.axvline(WARN, ls=(0, (2, 2)), lw=0.7, color=GREY, zorder=2)
ax.axhline(OBS, ls=(0, (1, 2)), lw=0.7, color=GREY, zorder=2)

ax.plot([PEAK], [peak["A_new_km2"]], marker="o", ms=4.5, mfc=RED, mec=RED, zorder=5)
ax.annotate(f"peak {PEAK:.0f} m\n{peak['A_new_km2']:.0f} km²",
            xy=(PEAK, peak["A_new_km2"]), xytext=(50.6, 122),
            textcoords="data", fontsize=7, color=RED, va="bottom", ha="right",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=RED,
                            shrinkA=1, shrinkB=3))

ax.text(WARN - 0.35, 128, "warning", fontsize=6.2, color=GREY,
        ha="right", va="bottom")
ax.text(46.4, 30, "16 July observation 26.9 km²\n(composite flood, 62% north)",
        fontsize=6.2, color=GREY, va="bottom", ha="left")

ax.set_xlabel("Water stage at Hengzhou (m, 85 datum)")
ax.set_ylabel("New inundation area (km²)")
ax.set_xlim(46, 58)
ax.set_ylim(0, 140)
ax.set_xticks([46, 48, 50, 52, 54, 56, 58])
ax.set_yticks([40, 80, 120])
ax.tick_params(direction="out", length=2.2, pad=3.5)

fig.tight_layout(pad=0.35)
for ext in ("pdf", "svg"):
    fig.savefig(os.path.join(FIG_DIR, f"fig_q3_peak_stage_nature.{ext}"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "fig_q3_peak_stage_nature.tiff"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "fig_q3_peak_stage_nature.png"), dpi=300, bbox_inches="tight")
print("stage range plotted:", stage.min(), stage.max(), "peak:", peak["A_new_km2"])
