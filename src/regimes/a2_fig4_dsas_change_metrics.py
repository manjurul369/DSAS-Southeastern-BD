"""Part A, step 2 - Fig. 4: alongshore DSAS shoreline-change metrics (1990-2025).

Six panels on one alongshore (TCD) axis: (a) full-period EPR, LRR and WLR; (b) the seven
5-year EPR profiles; (c) LRR/WLR significance from the 90% confidence interval; (d) NSM;
(e) SCE; (f) LR2/WR2. Thin lines/points are transect values; bold lines are 1-km centred
moving medians drawn for display only.

Inputs : results/regimes/01_tables/01_Transectwise_Integrated_Response_Database.csv (step a1)
         data/dsas/1990-2025/ (transect shapefile)
Outputs: results/regimes/06_dsas_change_metrics_figure/
           Fig4_DSAS_change_metrics_1990_2025 (.tif 600 dpi, .png, .pdf, .svg)
           plotting data and layout-QA tables (.csv)

Run from the repository root:  python src/regimes/a2_fig4_dsas_change_metrics.py
"""
import textwrap
import warnings

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, REGIMES_OUT, ensure  # noqa: E402

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # file output only (no display needed)
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, AutoMinorLocator, MaxNLocator

display = print

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#3A444B",
    "axes.labelcolor": "#1E2A31",
    "xtick.color": "#3A444B",
    "ytick.color": "#3A444B",
    "text.color": "#1E2A31",
    "axes.unicode_minus": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# =====================================================================
# 1. PATHS AND CONFIGURATION
# =====================================================================

RAW = DSAS_DIR

MASTER_FILE = REGIMES_OUT / "01_tables" / "01_Transectwise_Integrated_Response_Database.csv"

OUT = ensure(REGIMES_OUT / "06_dsas_change_metrics_figure")

EXPECTED_N = 1464
ID_FIELD, TCD_FIELD, ORDER_FIELD = "pk_uid", "tcd", "transorder"
WINDOW_KM, MIN_OBS = 1.0, 5

PERIODS = [
    ("1990–1995", "EPR_1990_1995"), ("1995–2000", "EPR_1995_2000"),
    ("2000–2005", "EPR_2000_2005"), ("2005–2010", "EPR_2005_2010"),
    ("2010–2015", "EPR_2010_2015"), ("2015–2020", "EPR_2015_2020"),
    ("2020–2025", "EPR_2020_2025"),
]

INTERVAL_COLORS = ["#264D8B", "#2477A8", "#189E9A", "#78AC47",
                   "#E5AD24", "#E8752A", "#C43C55"]

LONG_COLORS = {"EPR": "#214F87", "LRR": "#BB4565", "WLR": "#11958C",
               "NSM": "#287CB3", "SCE": "#D49A22", "LR2": "#7159A5", "WR2": "#3E8A5E"}

CI_COLORS = {"Significant erosion": "#B73C53", "Unresolved": "#E3E7EA",
             "Significant accretion": "#168A82"}

C_ACC, C_ERO = "#2A9D86", "#C85A68"
GRID = dict(color="#DCE1E5", linewidth=0.5, linestyle=":")

# =====================================================================
# 2. HELPERS
# =====================================================================

def normalize_id(value):
    if pd.isna(value):
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (ValueError, TypeError):
        pass
    return str(value).strip()


def numeric_array(df, field):
    if field not in df.columns:
        raise KeyError(f"Required master field missing: {field}")
    return pd.to_numeric(df[field], errors="coerce").to_numpy(dtype=float)


def moving_median(x_m, values, window_km=1.0, minimum_n=5):
    """Distance-based centred moving median (display only)."""
    x_m, values = np.asarray(x_m, float), np.asarray(values, float)
    half = window_km * 500.0
    out = np.full(len(values), np.nan)
    for i, c in enumerate(x_m):
        lo = np.searchsorted(x_m, c - half, side="left")
        hi = np.searchsorted(x_m, c + half, side="right")
        loc = values[lo:hi]
        loc = loc[np.isfinite(loc)]
        if len(loc) >= minimum_n:
            out[i] = np.median(loc)
    return out


def robust_symmetric(raws, smooths, q=99, pad=1.12):
    raw = np.concatenate([np.abs(np.asarray(a, float)[np.isfinite(a)]) for a in raws])
    sm = np.concatenate([np.abs(np.asarray(a, float)[np.isfinite(a)]) for a in smooths])
    return max(float(np.percentile(raw, q)), float(sm.max())) * pad


def robust_upper(raws, smooths, q=99, pad=1.12):
    raw = np.concatenate([np.asarray(a, float)[np.isfinite(a)] for a in raws])
    sm = np.concatenate([np.asarray(a, float)[np.isfinite(a)] for a in smooths])
    return max(float(np.percentile(raw, q)), float(sm.max())) * pad


# =====================================================================
# 3. INPUT VALIDATION
# =====================================================================

print("=" * 80)
print("STEP 1 — INPUT VALIDATION")
print("=" * 80)

if not RAW.exists():
    raise FileNotFoundError(f"DSAS raw directory not found: {RAW}")
if not MASTER_FILE.exists():
    raise FileNotFoundError(f"Master database not found: {MASTER_FILE}")

# =====================================================================
# 4. MASTER DATABASE
# =====================================================================

master = pd.read_csv(MASTER_FILE)
required = (["Transect_Key", "Response_Regime", "LongTerm_EPR", "LongTerm_NSM",
             "LongTerm_SCE", "LongTerm_LRR", "LongTerm_LCI90", "LongTerm_WLR",
             "LongTerm_WCI90", "LongTerm_LR2", "LongTerm_WR2"]
            + [f for _, f in PERIODS])
missing = [c for c in required if c not in master.columns]
if missing:
    raise KeyError(f"Missing master fields: {missing}")

master["_KEY"] = master["Transect_Key"].map(normalize_id)
if master["_KEY"].isna().any():
    raise ValueError("Null master keys.")
if master["_KEY"].duplicated().any():
    raise ValueError("Duplicate master keys.")
if len(master) != EXPECTED_N:
    raise ValueError(f"Expected {EXPECTED_N} master records; found {len(master)}.")
master_keys = set(master["_KEY"])
print("Master records:", len(master))

# =====================================================================
# 5. TRANSECT GEOMETRY AND SPATIAL ORDER
# =====================================================================

print("\nSTEP 2 — SPATIAL ORDERING")

period_folder = RAW / "1990-2025"
shp_candidates = [p for p in period_folder.rglob("*.shp") if p.name.lower() == "transects.shp"]
if len(shp_candidates) != 1:
    raise RuntimeError("Expected one 1990-2025 Transects.shp.")

transects = gpd.read_file(shp_candidates[0])
if transects.crs is None:
    raise ValueError("Transect CRS is missing.")
for field in [ID_FIELD, TCD_FIELD, ORDER_FIELD]:
    if field not in transects.columns:
        raise KeyError(f"Spatial field missing: {field}")

transects["_KEY"] = transects[ID_FIELD].map(normalize_id)
if transects["_KEY"].duplicated().any():
    raise ValueError("Duplicate geometry IDs.")

matched = transects[transects["_KEY"].isin(master_keys)].copy()
if len(matched) != EXPECTED_N:
    raise ValueError(f"Expected {EXPECTED_N} matched transects, found {len(matched)}.")
if set(matched["_KEY"]) != master_keys:
    raise ValueError("Transect and master IDs do not match.")

# Keep Transect_Key from the master database through the merge.
base = matched.merge(master, on="_KEY", how="inner", validate="one_to_one",
                     suffixes=("", "_master"))
if "Transect_Key" not in base.columns:
    base["Transect_Key"] = (base["Transect_Key_master"] if "Transect_Key_master" in base.columns
                            else base["_KEY"])
base["Transect_Key"] = base["Transect_Key"].map(normalize_id)
if base["Transect_Key"].isna().any() or base["Transect_Key"].duplicated().any():
    raise ValueError("Transect_Key was not preserved correctly.")

base[TCD_FIELD] = pd.to_numeric(base[TCD_FIELD], errors="coerce")
base[ORDER_FIELD] = pd.to_numeric(base[ORDER_FIELD], errors="coerce")
if base[[TCD_FIELD, ORDER_FIELD]].isna().any().any():
    raise ValueError("Missing TCD/transorder values.")

base = base.sort_values(TCD_FIELD).reset_index(drop=True)
x_m = base[TCD_FIELD].to_numpy(float)
x_km = x_m / 1000.0
order = base[ORDER_FIELD].to_numpy(float)

if not np.all(np.diff(x_m) > 0):
    raise ValueError("TCD is not strictly increasing.")
order_diff = np.diff(order)
if not (np.all(order_diff > 0) or np.all(order_diff < 0)):
    raise ValueError("TCD and transorder are inconsistent.")
if not np.all(np.isclose(np.abs(order_diff), 1.0)):
    raise ValueError("Nonconsecutive transect order detected.")

median_spacing = float(np.median(np.diff(x_m)))
print("Matched transects:", len(base))
print("Median transect spacing:", round(median_spacing, 2), "m")
print("Alongshore extent:", round(x_km[-1] - x_km[0], 3), "km")

# =====================================================================
# 6. METRICS
# =====================================================================

print("\nSTEP 3 — METRIC EXTRACTION")

def get_array(field):
    return numeric_array(base, field)

EPR_SHORT = np.vstack([get_array(f) for _, f in PERIODS])
LT_EPR, LT_NSM, LT_SCE = get_array("LongTerm_EPR"), get_array("LongTerm_NSM"), get_array("LongTerm_SCE")
LT_LRR, LT_LCI90 = get_array("LongTerm_LRR"), get_array("LongTerm_LCI90")
LT_WLR, LT_WCI90 = get_array("LongTerm_WLR"), get_array("LongTerm_WCI90")
LT_LR2, LT_WR2 = get_array("LongTerm_LR2"), get_array("LongTerm_WR2")

for name, vals in [("LongTerm_LCI90", LT_LCI90), ("LongTerm_WCI90", LT_WCI90)]:
    v = vals[np.isfinite(vals)]
    if len(v) and np.any(v < 0):
        raise ValueError(f"Negative {name} detected.")
for name, vals in [("LongTerm_LR2", LT_LR2), ("LongTerm_WR2", LT_WR2)]:
    v = vals[np.isfinite(vals)]
    if len(v) and (v.min() < -0.001 or v.max() > 1.001):
        raise ValueError(f"{name} outside [0,1]. Verify source representation.")


def classify_ci(rate, half_width):
    status = np.full(len(rate), -1, dtype=int)
    valid = np.isfinite(rate) & np.isfinite(half_width) & (half_width >= 0)
    lower, upper = rate - half_width, rate + half_width
    status[valid & (upper < 0)] = 0                      # significant erosion
    status[valid & (lower <= 0) & (upper >= 0)] = 1      # CI includes zero
    status[valid & (lower > 0)] = 2                      # significant accretion
    return status


LRR_STATUS, WLR_STATUS = classify_ci(LT_LRR, LT_LCI90), classify_ci(LT_WLR, LT_WCI90)
LRR_LOWER, LRR_UPPER = LT_LRR - LT_LCI90, LT_LRR + LT_LCI90
WLR_LOWER, WLR_UPPER = LT_WLR - LT_WCI90, LT_WLR + LT_WCI90

# display-only smoothed profiles
MED = {
    "EPR": moving_median(x_m, LT_EPR, WINDOW_KM, MIN_OBS),
    "LRR": moving_median(x_m, LT_LRR, WINDOW_KM, MIN_OBS),
    "WLR": moving_median(x_m, LT_WLR, WINDOW_KM, MIN_OBS),
    "NSM": moving_median(x_m, LT_NSM, WINDOW_KM, MIN_OBS),
    "SCE": moving_median(x_m, LT_SCE, WINDOW_KM, MIN_OBS),
    "LR2": moving_median(x_m, LT_LR2, WINDOW_KM, MIN_OBS),
    "WR2": moving_median(x_m, LT_WR2, WINDOW_KM, MIN_OBS),
}
MED_SHORT = [moving_median(x_m, EPR_SHORT[i], WINDOW_KM, MIN_OBS) for i in range(len(PERIODS))]

# =====================================================================
# 7. FIGURE LAYOUT
# =====================================================================

print("\nSTEP 4 — FIGURE CREATION")

FIG_W, FIG_H = 10.0, 12.1
GS_L, GS_R = 0.085, 0.955
GS_T, GS_B = 1 - 0.85 / FIG_H, 1.95 / FIG_H

fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
gs = fig.add_gridspec(6, 1, left=GS_L, right=GS_R, top=GS_T, bottom=GS_B,
                      height_ratios=[1.55, 1.95, 0.60, 1.05, 0.95, 0.90], hspace=0.62)
ax_a = fig.add_subplot(gs[0])
ax_b = fig.add_subplot(gs[1], sharex=ax_a)
ax_c = fig.add_subplot(gs[2], sharex=ax_a)
ax_d = fig.add_subplot(gs[3], sharex=ax_a)
ax_e = fig.add_subplot(gs[4], sharex=ax_a)
ax_f = fig.add_subplot(gs[5], sharex=ax_a)
axes = [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]

xmin = (x_m[0] - median_spacing / 2) / 1000
xmax = (x_m[-1] + median_spacing / 2) / 1000
clip_counts = {}


def zero_zones(ax, lo, hi):
    ax.axhspan(0, hi, color=C_ACC, alpha=0.040, linewidth=0, zorder=0)
    ax.axhspan(lo, 0, color=C_ERO, alpha=0.040, linewidth=0, zorder=0)
    ax.axhline(0, color="#2B343A", linewidth=0.8, zorder=2)


def dots(ax, values, color, alpha=0.09, s=3.4):
    ok = np.isfinite(values)
    ax.scatter(x_km[ok], values[ok], s=s, color=color, alpha=alpha,
               edgecolors="none", rasterized=True, zorder=2)


def line(ax, med, color, lw=1.6, label=None, z=4):
    ok = np.isfinite(med)
    ax.plot(x_km[ok], med[ok], color=color, linewidth=lw, solid_capstyle="round",
            solid_joinstyle="round", label=label, zorder=z)


def sign_fill(ax, med, alpha=0.20):
    ok = np.isfinite(med)
    ax.fill_between(x_km, 0, med, where=ok & (med > 0), color=C_ACC, alpha=alpha,
                    linewidth=0, interpolate=True, zorder=1)
    ax.fill_between(x_km, 0, med, where=ok & (med < 0), color=C_ERO, alpha=alpha,
                    linewidth=0, interpolate=True, zorder=1)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter})  {text}", loc="left", fontweight="bold", fontsize=8.8,
                 color="#1F3A4D", pad=7)


def header_legend(ax, handles, ncol, **kw):
    """Legend in the header band, right-aligned with the title line."""
    lg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                   ncol=ncol, frameon=False, borderaxespad=0.15, fontsize=7,
                   handlelength=kw.pop("handlelength", 1.8), handletextpad=0.5,
                   columnspacing=kw.pop("columnspacing", 1.4), labelspacing=0.3, **kw)
    return lg


def side_tags(ax, lo, hi):
    tr = ax.get_yaxis_transform()
    ax.text(1.012, (max(0, lo) + hi) / 2, "Accretion", transform=tr, rotation=90,
            ha="left", va="center", fontsize=6.8, fontweight="bold", color="#1B7F6C")
    ax.text(1.012, (lo + min(0, hi)) / 2, "Erosion", transform=tr, rotation=90,
            ha="left", va="center", fontsize=6.8, fontweight="bold", color="#A5404D")


def count_clipped(key, values, lo, hi):
    v = values[np.isfinite(values)]
    clip_counts[key] = clip_counts.get(key, 0) + int(np.sum((v < lo) | (v > hi)))


# ----------------------------- (a) overall rates --------------------
lim_a = robust_symmetric([LT_EPR, LT_LRR, LT_WLR], [MED["EPR"], MED["LRR"], MED["WLR"]])
zero_zones(ax_a, -lim_a, lim_a)
sign_fill(ax_a, MED["LRR"], 0.10)
for name, vals in (("EPR", LT_EPR), ("LRR", LT_LRR), ("WLR", LT_WLR)):
    dots(ax_a, vals, LONG_COLORS[name], alpha=0.07, s=3.0)
for name in ("EPR", "LRR", "WLR"):
    line(ax_a, MED[name], LONG_COLORS[name], lw=1.8)
    count_clipped("a", {"EPR": LT_EPR, "LRR": LT_LRR, "WLR": LT_WLR}[name], -lim_a, lim_a)
ax_a.set_ylim(-lim_a, lim_a)
ax_a.set_ylabel("Rate (m/year)")
panel_title(ax_a, "a", "Overall shoreline-change rates, 1990–2025")
header_legend(ax_a, [Line2D([0], [0], color=LONG_COLORS[k], lw=2.2, label=k)
                     for k in ("EPR", "LRR", "WLR")], 3)
side_tags(ax_a, -lim_a, lim_a)

# ----------------------------- (b) seven intervals ------------------
lim_b = robust_symmetric([EPR_SHORT], MED_SHORT)
zero_zones(ax_b, -lim_b, lim_b)
for i in range(len(PERIODS)):
    dots(ax_b, EPR_SHORT[i], INTERVAL_COLORS[i], alpha=0.05, s=3.0)
for i in range(len(PERIODS)):
    line(ax_b, MED_SHORT[i], INTERVAL_COLORS[i], lw=1.4)
count_clipped("b", EPR_SHORT.ravel(), -lim_b, lim_b)
ax_b.set_ylim(-lim_b, lim_b)
ax_b.set_ylabel("EPR (m/year)")
panel_title(ax_b, "b", "Interval-specific shoreline-change rates")
header_legend(ax_b, [Line2D([0], [0], color=INTERVAL_COLORS[i], lw=2.4, label=p)
                     for i, (p, _) in enumerate(PERIODS)], 7,
              handlelength=1.3, columnspacing=1.0)
side_tags(ax_b, -lim_b, lim_b)

# ----------------------------- (c) 90% CI status --------------------
ci_matrix = np.vstack([WLR_STATUS, LRR_STATUS])
ci_cmap = ListedColormap([CI_COLORS["Significant erosion"], CI_COLORS["Unresolved"],
                          CI_COLORS["Significant accretion"]])
ci_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], ci_cmap.N)
x_edges = np.r_[x_m[0] - median_spacing / 2, (x_m[:-1] + x_m[1:]) / 2,
                x_m[-1] + median_spacing / 2] / 1000
ax_c.pcolormesh(x_edges, [0, 1, 2], np.ma.masked_where(ci_matrix < 0, ci_matrix),
                cmap=ci_cmap, norm=ci_norm, shading="flat", rasterized=True)
for yv in (1.0,):
    ax_c.axhline(yv, color="white", linewidth=1.2, zorder=3)
ax_c.set_ylim(0, 2)
ax_c.set_yticks([0.5, 1.5])
ax_c.set_yticklabels(["WLR", "LRR"], fontweight="bold")
ax_c.tick_params(axis="y", length=0)
panel_title(ax_c, "c", "Full-period trend significance (90% confidence interval)")
ci_handles = [Patch(facecolor=CI_COLORS["Significant erosion"], label="Significant erosion"),
              Patch(facecolor=CI_COLORS["Unresolved"], edgecolor="#B9C1C7", linewidth=0.4,
                    label="CI includes zero"),
              Patch(facecolor=CI_COLORS["Significant accretion"], label="Significant accretion")]
if (ci_matrix < 0).any():
    ci_handles.append(Patch(facecolor="white", edgecolor="#B9C1C7", linewidth=0.4,
                            label="Not assessed"))
header_legend(ax_c, ci_handles, len(ci_handles), handlelength=1.2, columnspacing=1.2)

# ----------------------------- (d) NSM -------------------------------
lim_d = robust_symmetric([LT_NSM], [MED["NSM"]])
zero_zones(ax_d, -lim_d, lim_d)
sign_fill(ax_d, MED["NSM"], 0.16)
dots(ax_d, LT_NSM, LONG_COLORS["NSM"], alpha=0.09)
line(ax_d, MED["NSM"], LONG_COLORS["NSM"], lw=1.7)
count_clipped("d", LT_NSM, -lim_d, lim_d)
ax_d.set_ylim(-lim_d, lim_d)
ax_d.set_ylabel("NSM (m)")
panel_title(ax_d, "d", "Full-period net shoreline movement, 1990–2025")
side_tags(ax_d, -lim_d, lim_d)

# ----------------------------- (e) SCE -------------------------------
lim_e = robust_upper([LT_SCE], [MED["SCE"]])
ok = np.isfinite(MED["SCE"])
ax_e.fill_between(x_km, 0, MED["SCE"], where=ok, color=LONG_COLORS["SCE"], alpha=0.16,
                  linewidth=0, zorder=1)
dots(ax_e, LT_SCE, LONG_COLORS["SCE"], alpha=0.09)
line(ax_e, MED["SCE"], LONG_COLORS["SCE"], lw=1.7)
count_clipped("e", LT_SCE, 0, lim_e)
ax_e.set_ylim(0, lim_e)
ax_e.set_ylabel("SCE (m)")
panel_title(ax_e, "e", "Full-period shoreline-change envelope, 1990–2025")

# ----------------------------- (f) R² --------------------------------
for key, vals in (("LR2", LT_LR2), ("WR2", LT_WR2)):
    dots(ax_f, vals, LONG_COLORS[key], alpha=0.08, s=3.0)
for key in ("LR2", "WR2"):
    line(ax_f, MED[key], LONG_COLORS[key], lw=1.7)
ax_f.set_ylim(0, 1.04)
ax_f.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax_f.set_ylabel("R$^{2}$")
panel_title(ax_f, "f", "Full-period regression goodness-of-fit")
header_legend(ax_f, [Line2D([0], [0], color=LONG_COLORS["LR2"], lw=2.2,
                            label="Linear regression (LR$^{2}$)"),
                     Line2D([0], [0], color=LONG_COLORS["WR2"], lw=2.2,
                            label="Weighted regression (WR$^{2}$)")], 2)

# ----------------------------- common axis formatting ---------------
for ax in axes:
    ax.set_xlim(xmin, xmax)
    ax.margins(x=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", direction="out", length=3, width=0.6, pad=3)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(axis="x", **GRID)
for ax in (ax_a, ax_b, ax_d, ax_e, ax_f):
    ax.grid(axis="y", **GRID)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="y", which="minor", length=1.8, width=0.5)
ax_f.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
for ax in axes[:-1]:
    ax.tick_params(axis="x", labelbottom=False)
ax_f.set_xlabel("DSAS alongshore chainage (km; increasing TCD)", labelpad=6)

# keep y-label positions aligned across all panels
fig.align_ylabels(axes)

fig.text(GS_L, 1 - 0.30 / FIG_H,
         "Integrated alongshore shoreline dynamics along the Char Sarat–Patenga "
         "coastal corridor, Bangladesh (1990–2025)",
         fontsize=11.5, fontweight="bold", color="#173D50", ha="left", va="center")

# =====================================================================
# 8. SHARED KEY + FOOTNOTE (positioned from measured geometry)
# =====================================================================

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()

xl_bb = ax_f.xaxis.label.get_window_extent(renderer).transformed(inv)
cursor = xl_bb.y0 - 0.020

key_handles = [
    Line2D([0], [0], linestyle="none", marker="o", markersize=3.4, markerfacecolor="#7C8B98",
           markeredgecolor="none", alpha=0.75, label="Individual transect values"),
    Line2D([0], [0], color="#2B343A", lw=1.8,
           label=f"{WINDOW_KM:g}-km centred moving median (display only)"),
    Patch(facecolor=C_ACC, alpha=0.35, edgecolor="none", label="Accretion (positive)"),
    Patch(facecolor=C_ERO, alpha=0.35, edgecolor="none", label="Erosion (negative)"),
]
key = fig.legend(handles=key_handles, loc="upper left", bbox_to_anchor=(GS_L, cursor),
                 ncol=4, frameon=False, fontsize=7.2, handlelength=1.8, handletextpad=0.6,
                 columnspacing=2.0, borderaxespad=0.0, alignment="left",
                 title="Panels a, b, d, e, f", title_fontsize=7.6)
key.get_title().set_fontweight("bold")
key._legend_box.align = "left"
fig.canvas.draw()
cursor = key.get_window_extent(renderer).transformed(inv).y0 - 0.016

n_clip_total = sum(clip_counts.values())
note = (
    "EPR, LRR and WLR are in m/year; NSM and SCE are distances in m; LR\u00b2 and WR\u00b2 are "
    "dimensionless. LRR and WLR significance (panel c) uses the stored transect-level 90% "
    "confidence-interval half-width: erosion if the upper limit is below zero, accretion if the "
    "lower limit is above zero, otherwise the interval includes zero. Moving medians are for "
    "visualisation only and never replace the original DSAS values. Vertical axes show the "
    f"central range of the data; {n_clip_total:,} individual values beyond it are not drawn but "
    "remain in the source data."
)
foot = fig.text(GS_L, cursor, textwrap.fill(note, 150), fontsize=6.4, color="#6A767E",
                ha="left", va="top", linespacing=1.45)

# =====================================================================
# 9. LAYOUT QA
# =====================================================================

fig.canvas.draw()
items = []


def add_text(obj):
    if isinstance(obj, mtext.Text) and obj.get_visible() and obj.get_text().strip():
        items.append((obj.get_text().replace("\n", " / ")[:40], obj.get_window_extent(renderer)))


for ax in axes:
    add_text(ax._left_title)
    add_text(ax.yaxis.label)
    for t in ax.texts:
        add_text(t)
    lg = ax.get_legend()
    if lg is not None:
        for t in lg.get_texts():
            add_text(t)
    y0_, y1_ = ax.get_ylim()
    for t in ax.get_yticklabels():
        if y0_ <= t.get_position()[1] <= y1_:
            add_text(t)
add_text(ax_f.xaxis.label)
x0_, x1_ = ax_f.get_xlim()
for t in ax_f.get_xticklabels():
    if x0_ <= t.get_position()[0] <= x1_:
        add_text(t)
for t in fig.texts:
    add_text(t)
add_text(key.get_title())
for t in key.get_texts():
    add_text(t)

issues, tol, fb = [], 1.0, fig.bbox
for k, (n1, b1) in enumerate(items):
    if b1.x0 < fb.x0 - tol or b1.y0 < fb.y0 - tol or b1.x1 > fb.x1 + tol or b1.y1 > fb.y1 + tol:
        issues.append({"Type": "Off-canvas", "Text A": n1, "Text B": ""})
    for n2, b2 in items[k + 1:]:
        if (b1.x0 < b2.x1 - tol and b2.x0 < b1.x1 - tol and
                b1.y0 < b2.y1 - tol and b2.y0 < b1.y1 - tol):
            issues.append({"Type": "Overlap", "Text A": n1, "Text B": n2})
qa_df = pd.DataFrame(issues, columns=["Type", "Text A", "Text B"])
qa_df.to_csv(OUT / "Figure_Layout_QA.csv", index=False)
print(f"Layout QA: {len(items)} text objects checked | {len(qa_df)} issue(s)")
if len(qa_df):
    display(qa_df)

# =====================================================================
# 10. EXPORT
# =====================================================================

print("\nSTEP 5 — FIGURE EXPORT")
BASE_NAME = OUT / "Fig4_DSAS_change_metrics_1990_2025"
kw = dict(bbox_inches="tight", facecolor="white", pad_inches=0.08)
fig.savefig(str(BASE_NAME) + ".png", dpi=600, **kw)
try:
    fig.savefig(str(BASE_NAME) + ".tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **kw)
except Exception:
    fig.savefig(str(BASE_NAME) + ".tif", dpi=600, **kw)
fig.savefig(str(BASE_NAME) + ".pdf", **kw)
fig.savefig(str(BASE_NAME) + ".svg", **kw)

# =====================================================================
# 11. SOURCE DATA + QA TABLES
# =====================================================================

source = pd.DataFrame({
    "Transect_Key": base["Transect_Key"].astype(str), "Transorder": order,
    "TCD_m": x_m, "TCD_km": x_km, "Response_Regime": base["Response_Regime"].astype(str).str.strip(),
    "LongTerm_EPR_m_per_year": LT_EPR, "LongTerm_NSM_m": LT_NSM, "LongTerm_SCE_m": LT_SCE,
    "LongTerm_LRR_m_per_year": LT_LRR, "LongTerm_LCI90_m_per_year": LT_LCI90,
    "LRR_CI_Lower_m_per_year": LRR_LOWER, "LRR_CI_Upper_m_per_year": LRR_UPPER,
    "WLR_m_per_year": LT_WLR, "WCI90_m_per_year": LT_WCI90,
    "WLR_CI_Lower_m_per_year": WLR_LOWER, "WLR_CI_Upper_m_per_year": WLR_UPPER,
    "LR2": LT_LR2, "WR2": LT_WR2,
})
for i, (period, _) in enumerate(PERIODS):
    source[f"EPR_{period}_m_per_year"] = EPR_SHORT[i]
source.to_csv(OUT / "Fig4_source_data.csv", index=False, encoding="utf-8-sig")

status_summary = pd.DataFrame([{
    "Metric": name,
    "Significant_erosion_n": int(np.sum(s == 0)), "Unresolved_n": int(np.sum(s == 1)),
    "Significant_accretion_n": int(np.sum(s == 2)), "Missing_n": int(np.sum(s < 0)),
} for name, s in (("LRR", LRR_STATUS), ("WLR", WLR_STATUS))])
status_summary.to_csv(OUT / "90CI_Status_Summary.csv", index=False)

qa_rows = []
for name, arr in {"Overall_EPR": LT_EPR, "Overall_LRR": LT_LRR, "Overall_WLR": LT_WLR,
                  "Overall_NSM": LT_NSM, "Overall_SCE": LT_SCE, "LR2": LT_LR2,
                  "WR2": LT_WR2}.items():
    v = arr[np.isfinite(arr)]
    qa_rows.append({"Metric": name, "Valid_n": len(v), "Missing_n": int(np.isnan(arr).sum()),
                    "Minimum": float(v.min()) if len(v) else np.nan,
                    "Median": float(np.median(v)) if len(v) else np.nan,
                    "Maximum": float(v.max()) if len(v) else np.nan})
pd.DataFrame(qa_rows).to_csv(OUT / "Metric_QA_Summary.csv", index=False)

report = f"""FIG. 4 - INTEGRATED ALONGSHORE DSAS SHORELINE-CHANGE METRICS
=============================================================
Study period: 1990-2025 | Matched transects: {len(base)} | Excluded unmatched ID: 1465
CRS of source geometry: {transects.crs}
Alongshore order: TCD ascending; consistency with transorder verified.

Panels: (a) EPR/LRR/WLR m/year; (b) seven 5-year EPR profiles m/year;
(c) LRR/WLR 90% CI status; (d) NSM m; (e) SCE m; (f) LR2/WR2.
Display: {WINDOW_KM:g}-km centred moving median (min {MIN_OBS} transects); individual
observations shown as faint dots; all panels share the TCD axis.
Individual values outside displayed y-ranges (not drawn, retained in data): {clip_counts}
Layout QA: {len(items)} text objects checked, {len(qa_df)} overlap/off-canvas issue(s).

The moving median is descriptive. The 90% CI status uses the stored transect-level
CI half-width. Transect_Key is preserved from the master database during the merge.
"""
(OUT / "Figure_Method_QA_Report.txt").write_text(report, encoding="utf-8")

assert len(base) == EXPECTED_N
assert base["Transect_Key"].nunique() == EXPECTED_N
assert EPR_SHORT.shape == (7, EXPECTED_N)
assert source["Transect_Key"].notna().all()

print("\n" + "=" * 80)
print("FIG. 4 — COMPLETED SUCCESSFULLY")
print("=" * 80)
print("Transects:", len(base), "| panels: 6")
print("\n90% confidence status:")
print(status_summary.to_string(index=False))
print("\nFIGURES:")
for ext in (".png", ".tif", ".pdf", ".svg"):
    print(str(BASE_NAME) + ext)
print("\nOutput directory:", OUT)
