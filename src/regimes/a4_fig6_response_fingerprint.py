"""Part A, step 4 - Fig. 6: alongshore response fingerprint (1990-2025).

One axis with three layers: the seven 5-year EPR values of every transect (main matrix),
the full-period LRR significance at 90% confidence and the response regime (upper strips),
plotted against alongshore distance from the baseline origin.

Inputs : results/regimes/01_tables/01_Transectwise_Integrated_Response_Database.csv (step a1)
         data/dsas/  (transect and baseline geometry)
Outputs: results/regimes/04_figures/Fig6_alongshore_response_fingerprint_1990_2025
         (.tif 600 dpi, .png, .pdf, .svg) and a layout-QA table in 02_quality_assurance/

Run from the repository root:  python src/regimes/a4_fig6_response_fingerprint.py
"""
import re
import warnings

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, REGIMES_OUT  # noqa: E402

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # file output only (no display needed)
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, AutoMinorLocator, FuncFormatter

from shapely.geometry import LineString
from shapely.ops import unary_union, linemerge, nearest_points
display = print

# ==============================================================================
# 0. GLOBAL JOURNAL STYLE
# ==============================================================================

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#2B2B2B",
    "axes.labelcolor": "#1E1E1E",
    "xtick.color": "#2B2B2B",
    "ytick.color": "#2B2B2B",
    "xtick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "pdf.fonttype": 42,      # embed TrueType (editable text in Illustrator)
    "ps.fonttype": 42,
    "svg.fonttype": "path",  # exact glyphs, no missing-font problems
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "axes.unicode_minus": True,
})

# ==============================================================================
# 1. PATHS
# ==============================================================================

RAW_ROOT = DSAS_DIR
RESULT_ROOT = REGIMES_OUT

TABLE_ROOT = RESULT_ROOT / "01_tables"
QA_ROOT = RESULT_ROOT / "02_quality_assurance"
FIGURE_ROOT = RESULT_ROOT / "04_figures"

FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
QA_ROOT.mkdir(parents=True, exist_ok=True)

MASTER_FILE = TABLE_ROOT / "01_Transectwise_Integrated_Response_Database.csv"

if not RAW_ROOT.exists():
    raise FileNotFoundError(f"DSAS raw folder not found: {RAW_ROOT}")
if not MASTER_FILE.exists():
    raise FileNotFoundError(f"Integrated analytical database not found: {MASTER_FILE}")

master = pd.read_csv(MASTER_FILE)
master["Transect_Key"] = master["Transect_Key"].astype(str).str.strip()

PERIODS = ["1990_1995", "1995_2000", "2000_2005", "2005_2010",
           "2010_2015", "2015_2020", "2020_2025"]
PERIOD_LABELS = [p.replace("_", "–") for p in PERIODS]

# ==============================================================================
# 2. VALIDATION
# ==============================================================================

for col in ["Transect_Key", "Response_Regime", "LongTerm_LRR_90CI_Status", "LongTerm_LRR"]:
    if col not in master.columns:
        raise ValueError(f"Required column missing: {col}")

for p in PERIODS:
    for prefix in ["EPR", "EPRunc", "Status"]:
        if f"{prefix}_{p}" not in master.columns:
            raise ValueError(f"Required interval field missing: {prefix}_{p}")

if master["Transect_Key"].duplicated().any():
    raise ValueError("Duplicate Transect_Key detected in master database.")

# ==============================================================================
# 3. COLOUR DESIGN
# ==============================================================================
# EPR: erosion = deep burgundy -> coral; zero = warm ivory; accretion = aqua -> deep ocean
# (diverging, luminance-symmetric, colour-blind-safe red/teal axis)

EPR_CMAP = LinearSegmentedColormap.from_list(
    "Coastal_Response",
    ["#4A0F2B", "#8E2243", "#C9504F", "#EC9A7A", "#F6EFE4",
     "#9DD4CB", "#43A6AE", "#16788A", "#083F5C"],
    N=512,
)

REGIME_COLORS = {
    "Persistent retreat": "#6B1535",
    "Erosion-dominant oscillation": "#D8644E",
    "Accretion-dominant oscillation": "#1F8A9E",
    "Balanced oscillation": "#8B6DB0",
    "Low-signal / uncertainty-dominated": "#8E9AA3",
    "Insufficient temporal coverage": "#E3DED3",
}

REGIME_SHORT = {
    "Persistent retreat": "Persistent retreat",
    "Erosion-dominant oscillation": "Erosion-led oscillation",
    "Accretion-dominant oscillation": "Accretion-led oscillation",
    "Balanced oscillation": "Balanced oscillation",
    "Low-signal / uncertainty-dominated": "Low signal",
    "Insufficient temporal coverage": "Insufficient data",
}

REGIME_ORDER = list(REGIME_COLORS.keys())

LRR_COLORS = {
    "Significant erosion": "#6B1535",
    "Not significant at 90%": "#E9E4D8",
    "Significant accretion": "#083F5C",
    "Not assessed": "#C3C9CE",
}

UNRESOLVED_COLOR = "#C9CED3"
MISSING_COLOR = "#FAF8F3"

unknown = set(master["Response_Regime"].dropna().unique()) - set(REGIME_COLORS)
if unknown:
    raise ValueError(f"Unrecognised response classes: {unknown}")

# ==============================================================================
# 4. GEOMETRY SELECTION
# ==============================================================================

def normalize_name(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def normalize_id(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip()
    try:
        n = float(value)
        if np.isfinite(n) and n.is_integer():
            return str(int(n))
    except Exception:
        pass
    return value


def find_id_field(frame):
    aliases = ["TransectID", "Transect_ID", "Transect Id", "TransOrder",
               "TransectOrder", "Transect", "ID", "OBJECTID"]
    lookup = {normalize_name(c): c for c in frame.columns}
    for alias in aliases:
        key = normalize_name(alias)
        if key in lookup:
            return lookup[key]
    return None


def create_key(frame, id_field):
    ids = frame[id_field].apply(normalize_id)
    if ids.isna().any():
        raise ValueError("Missing IDs in geometry dataset.")
    if ids.duplicated().any():
        bcol = next((c for c in frame.columns
                     if normalize_name(c) in ("BASELINEID", "BASELINE")), None)
        if bcol is None:
            raise ValueError("Duplicate transect IDs without BaselineID.")
        ids = frame[bcol].astype(str) + "::" + ids.astype(str)
    if ids.duplicated().any():
        raise ValueError("Composite transect identifier is still duplicated.")
    return ids


master_keys = set(master["Transect_Key"])
shape_candidates = []

for shp in RAW_ROOT.rglob("Transects.shp"):
    try:
        gdf = gpd.read_file(shp)
        if gdf.crs is None:
            continue
        id_field = find_id_field(gdf)
        if id_field is None:
            continue
        gdf = gdf.copy()
        gdf["Transect_Key"] = create_key(gdf, id_field)
        overlap = len(set(gdf["Transect_Key"]) & master_keys)
        shape_candidates.append({
            "path": shp, "data": gdf,
            "coverage": overlap / max(1, len(master)),
            "overlap": overlap,
            "full": "1990-2025" in str(shp).replace("_", "-"),
        })
    except Exception as error:
        print("Skipped:", shp, error)

if not shape_candidates:
    raise RuntimeError("No usable transect shapefile found.")

full_shapes = [x for x in shape_candidates if x["full"] and x["coverage"] >= 0.95]
selected = max(full_shapes or shape_candidates, key=lambda x: x["coverage"])

if selected["coverage"] < 0.95:
    raise ValueError("Geometry coverage below 95%. Reconcile identifiers before plotting.")

transects = selected["data"].copy()
selected_path = selected["path"]

transects = transects.merge(master, on="Transect_Key", how="inner", validate="one_to_one")
if len(transects) != selected["overlap"]:
    raise ValueError("Unexpected geometry join mismatch.")

print("Selected geometry:", selected_path)
print("Spatially matched transects:", len(transects))

# ==============================================================================
# 5. PROJECTION + BASELINE
# ==============================================================================

try:
    MAP_CRS = transects.estimate_utm_crs()
except Exception:
    MAP_CRS = transects.crs
if MAP_CRS is None:
    raise ValueError("Cannot establish suitable projected CRS.")

transects = transects.to_crs(MAP_CRS)
print("Map projection:", MAP_CRS)

baseline_path = selected_path.parent / "Baseline.shp"
if not baseline_path.exists():
    raise FileNotFoundError("Matching Baseline.shp was not found beside Transects.shp.")

baseline_gdf = gpd.read_file(baseline_path)
if baseline_gdf.crs is None:
    raise ValueError("Baseline layer has no CRS.")
baseline_gdf = baseline_gdf.to_crs(MAP_CRS)

baseline_union = unary_union([g for g in baseline_gdf.geometry
                              if g is not None and not g.is_empty])
try:
    merged_baseline = linemerge(baseline_union)
except Exception:
    merged_baseline = baseline_union


def get_lines(geometry):
    if geometry.geom_type == "LineString":
        return [geometry]
    if geometry.geom_type == "MultiLineString":
        return list(geometry.geoms)
    if geometry.geom_type == "GeometryCollection":
        return [g for g in geometry.geoms if g.geom_type == "LineString"]
    return []


baseline_lines = get_lines(merged_baseline)
if not baseline_lines:
    raise ValueError("Could not extract usable baseline line geometry.")

if len(baseline_lines) == 1:
    ordered_lines = baseline_lines
else:
    centroids = np.array([ln.centroid.coords[0] for ln in baseline_lines])
    centred = centroids - centroids.mean(axis=0)
    _, _, vh = np.linalg.svd(centred, full_matrices=False)
    axis = vh[0]
    if axis[0] < 0 or (abs(axis[0]) < 1e-10 and axis[1] < 0):
        axis = -axis
    order = np.argsort(centroids @ axis)
    ordered_lines = []
    for idx in order:
        coords = np.asarray(baseline_lines[idx].coords)
        if np.dot(coords[-1] - coords[0], axis) < 0:
            coords = coords[::-1]
        ordered_lines.append(LineString(coords))
    print("NOTE: Multiple disconnected baseline components; "
          "chainage uses approximate component ordering.")

component_offsets, cumulative, previous_end = [], 0.0, None
for line in ordered_lines:
    start_point = line.interpolate(0)
    end_point = line.interpolate(line.length)
    if previous_end is not None:
        cumulative += previous_end.distance(start_point)
    component_offsets.append(cumulative)
    cumulative += line.length
    previous_end = end_point

# ==============================================================================
# 6. ALONGSHORE CHAINAGE
# ==============================================================================

def get_main_line(geom):
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "LineString":
        return geom
    if geom.geom_type == "MultiLineString":
        return max(geom.geoms, key=lambda g: g.length)
    return None


def baseline_chainage(point):
    idx = int(np.argmin([ln.distance(point) for ln in ordered_lines]))
    line = ordered_lines[idx]
    nearest = nearest_points(line, point)[0]
    return component_offsets[idx] + line.project(nearest)


chainages, baseline_distances = [], []
for geom in transects.geometry:
    line = get_main_line(geom)
    if line is None:
        chainages.append(np.nan)
        baseline_distances.append(np.nan)
        continue
    mid = line.interpolate(0.5, normalized=True)
    chainages.append(baseline_chainage(mid))
    baseline_distances.append(min(c.distance(mid) for c in ordered_lines))

transects["Alongshore_m"] = chainages
transects["Baseline_Distance_m"] = baseline_distances
transects = transects.dropna(subset=["Alongshore_m"]).copy()
transects = transects.sort_values("Alongshore_m", kind="mergesort").reset_index(drop=True)

centres = transects["Alongshore_m"].to_numpy(dtype=float).copy()  # writable copy (pandas >= 3)
tie_count = 0
for i in range(1, len(centres)):
    if centres[i] <= centres[i - 1]:
        centres[i] = centres[i - 1] + 0.001  # 1-mm display offset only
        tie_count += 1

transects["Plot_Chainage_m"] = centres
transects["Alongshore_km"] = centres / 1000.0

if tie_count:
    print(f"Minor plotting tie resolution: {tie_count} locations (1-mm display offset).")

print("Median transect-midpoint distance from baseline:",
      f"{transects['Baseline_Distance_m'].median():.2f} m")
print("P95 transect-midpoint distance from baseline:",
      f"{transects['Baseline_Distance_m'].quantile(0.95):.2f} m")

# ==============================================================================
# 7. CELL EDGES
# ==============================================================================

centres_km = transects["Alongshore_km"].to_numpy()
if len(centres_km) < 2:
    raise ValueError("Not enough spatially ordered transects.")

dx = np.diff(centres_km)
if len(dx[dx > 0]) == 0:
    raise ValueError("Invalid alongshore spacing.")

x_edges = np.concatenate([
    [max(0.0, centres_km[0] - dx[0] / 2)],
    (centres_km[:-1] + centres_km[1:]) / 2,
    [centres_km[-1] + dx[-1] / 2],
])
if np.any(np.diff(x_edges) <= 0):
    raise ValueError("Alongshore cell edges not strictly increasing.")

N = len(transects)

# ==============================================================================
# 8. EPR MATRIX + COLOUR SCALE
# ==============================================================================

epr_matrix = np.vstack([
    pd.to_numeric(transects[f"EPR_{p}"], errors="coerce").to_numpy(dtype=float)
    for p in PERIODS
])
status_matrix = np.vstack([
    transects[f"Status_{p}"].fillna("Missing").astype(str).to_numpy()
    for p in PERIODS
])
if epr_matrix.shape != (7, N):
    raise ValueError("Unexpected temporal response matrix dimensions.")

directional = []
for i in range(7):
    ok = np.isin(status_matrix[i], ["Erosion", "Accretion"]) & np.isfinite(epr_matrix[i])
    directional.extend(np.abs(epr_matrix[i, ok]))
directional = np.asarray(directional, dtype=float)
if len(directional) == 0:
    raise ValueError("No valid uncertainty-screened EPR observations.")

raw_limit = max(float(np.nanpercentile(directional, 98)), 0.01)

# Round the limit up to 2 significant figures, then choose a clean tick step
_mag = 10 ** (np.floor(np.log10(raw_limit)) - 1)
EPR_LIMIT = float(np.ceil(raw_limit / _mag) * _mag)

_steps = [m * 10 ** k for k in range(-3, 5) for m in (1, 2, 5)]
EPR_STEP = max(st for st in _steps if EPR_LIMIT / st >= 2)
_m = int(np.floor(EPR_LIMIT / EPR_STEP + 1e-9))
EPR_TICKS = np.arange(-_m, _m + 1) * EPR_STEP

EPR_NORM = TwoSlopeNorm(vmin=-EPR_LIMIT, vcenter=0, vmax=EPR_LIMIT)
print(f"Robust EPR colour limit: ±{EPR_LIMIT:g} m/year (98th percentile = {raw_limit:.2f} m/year)")

epr_colors = np.zeros((7, N, 4))
c_unres, c_miss = to_rgba(UNRESOLVED_COLOR), to_rgba(MISSING_COLOR)
for i in range(7):
    for j in range(N):
        v, s = epr_matrix[i, j], status_matrix[i, j]
        if s in ("Erosion", "Accretion") and np.isfinite(v):
            epr_colors[i, j] = EPR_CMAP(EPR_NORM(np.clip(v, -EPR_LIMIT, EPR_LIMIT)))
        elif s == "Unresolved":
            epr_colors[i, j] = c_unres
        else:
            epr_colors[i, j] = c_miss

regime_values = (transects["Response_Regime"]
                 .fillna("Insufficient temporal coverage").astype(str).to_numpy())
regime_rgba = np.array([to_rgba(REGIME_COLORS[v]) for v in regime_values])

lrr_values = (transects["LongTerm_LRR_90CI_Status"]
              .fillna("Not assessed").astype(str).to_numpy())
lrr_rgba = np.array([to_rgba(LRR_COLORS.get(v, LRR_COLORS["Not assessed"]))
                     for v in lrr_values])

# ==============================================================================
# 9. FIGURE GEOMETRY (one axis)
# ==============================================================================
# Vertical layout (data units):
#   0 – 7      : 7 EPR rows (latest at bottom, earliest at top)
#   7.30–7.80  : LRR significance strip
#   8.00–8.45  : response-regime strip

Y_LRR = (7.30, 7.80)
Y_REG = (8.00, 8.50)
Y_MIN, Y_MAX = -0.05, 8.58

FIG_W, FIG_H = 7.6, 6.7           # inches (double-column width)
AX_L, AX_B, AX_W, AX_H = 0.150, 0.315, 0.735, 0.650

fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
ax = fig.add_axes([AX_L, AX_B, AX_W, AX_H])


def fig_y(v):
    return AX_B + AX_H * (v - Y_MIN) / (Y_MAX - Y_MIN)


def cells(colors, y0, y1, z=2):
    polys = [[(x_edges[j], y0), (x_edges[j + 1], y0),
              (x_edges[j + 1], y1), (x_edges[j], y1)] for j in range(N)]
    # edge colour = face colour removes anti-aliasing seams between cells
    return PolyCollection(polys, facecolors=colors, edgecolors=colors,
                          linewidths=0.25, antialiased=False,
                          rasterized=True, zorder=z)


# Main matrix
for display_row in range(7):
    original_row = 6 - display_row
    ax.add_collection(cells(epr_colors[original_row], display_row, display_row + 1))

ax.add_collection(cells(lrr_rgba, *Y_LRR))
ax.add_collection(cells(regime_rgba, *Y_REG))

# White row separators inside the matrix
for y in range(1, 7):
    ax.axhline(y, color="white", linewidth=0.8, zorder=4)

# Crisp outlines around each block
x0, x1 = x_edges[0], x_edges[-1]
for (ya, yb) in [(0, 7), Y_LRR, Y_REG]:
    ax.add_patch(Rectangle((x0, ya), x1 - x0, yb - ya, fill=False,
                           edgecolor="#2B2B2B", linewidth=0.6, zorder=6))

# ==============================================================================
# 10. AXIS FORMATTING
# ==============================================================================

ax.set_xlim(x0, x1)
ax.set_ylim(Y_MIN, Y_MAX)

row_centres = [6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]
strip_centres = [sum(Y_LRR) / 2, sum(Y_REG) / 2]

ax.set_yticks(row_centres + strip_centres)
ax.set_yticklabels(PERIOD_LABELS + ["LRR (90% CI)", "Response regime"], fontsize=7.5)

# Make strip labels bold to separate them from epoch labels
for lbl in ax.get_yticklabels()[7:]:
    lbl.set_fontweight("bold")

ax.set_xlabel("Alongshore distance from baseline origin (km)", fontsize=8.5, labelpad=6)
ax.xaxis.set_major_locator(MaxNLocator(9))
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.tick_params(axis="x", which="major", direction="out", length=3.5, labelsize=7.5)
ax.tick_params(axis="x", which="minor", direction="out", length=2.0)
ax.tick_params(axis="y", length=0, pad=4)

for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_linewidth(0.7)

# Rotated group label for the epoch rows
fig.text(0.018, fig_y(3.5), "Epoch-wise shoreline change rate",
         rotation=90, va="center", ha="center", fontsize=8.5, color="#1E1E1E")

# ==============================================================================
# 11. COLOUR BAR (m/year)
# ==============================================================================

sm = ScalarMappable(norm=EPR_NORM, cmap=EPR_CMAP)
sm.set_array([])

CB_X, CB_W = AX_L + AX_W + 0.028, 0.013
cax = fig.add_axes([CB_X, fig_y(0.0), CB_W, fig_y(7.0) - fig_y(0.0)])
cbar = fig.colorbar(sm, cax=cax, orientation="vertical", extend="both")

cbar.set_ticks(EPR_TICKS)
cbar.ax.yaxis.set_major_formatter(FuncFormatter(
    lambda v, _: "0" if abs(v) < 1e-9 else (f"+{v:g}" if v > 0 else f"\u2212{abs(v):g}")))
cbar.set_label("EPR (m/year)", fontsize=8.5, labelpad=7)
cbar.ax.tick_params(labelsize=7.2, length=2.5, width=0.6)
cbar.outline.set_linewidth(0.6)

fig.text(CB_X + CB_W / 2, fig_y(7.0) + 0.012, "Accretion",
         ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#083F5C")
fig.text(CB_X + CB_W / 2, fig_y(0.0) - 0.012, "Erosion",
         ha="center", va="top", fontsize=7.2, fontweight="bold", color="#6B1535")

# ==============================================================================
# 12. LEGENDS (three titled groups)
# ==============================================================================

counts = master["Response_Regime"].value_counts().reindex(REGIME_ORDER, fill_value=0)

regime_handles = []
for cat in REGIME_ORDER:
    n = int(counts[cat])
    if n == 0:
        continue
    regime_handles.append(Patch(
        facecolor=REGIME_COLORS[cat], edgecolor="#555555", linewidth=0.3,
        label=f"{REGIME_SHORT[cat]}  {n:,} ({100 * n / len(master):.1f}%)"))

lrr_handles = [
    Patch(facecolor=LRR_COLORS["Significant erosion"], edgecolor="#555555", linewidth=0.3,
          label="Significant erosion"),
    Patch(facecolor=LRR_COLORS["Not significant at 90%"], edgecolor="#555555", linewidth=0.3,
          label="Not significant"),
    Patch(facecolor=LRR_COLORS["Significant accretion"], edgecolor="#555555", linewidth=0.3,
          label="Significant accretion"),
    Patch(facecolor=LRR_COLORS["Not assessed"], edgecolor="#555555", linewidth=0.3,
          label="Not assessed"),
]

state_handles = [
    Patch(facecolor=UNRESOLVED_COLOR, edgecolor="#555555", linewidth=0.3,
          label="Unresolved (within uncertainty)"),
    Patch(facecolor=MISSING_COLOR, edgecolor="#555555", linewidth=0.3,
          label="Missing interval"),
]

common = dict(frameon=False, fontsize=7.2, handlelength=1.3, handleheight=0.95,
              labelspacing=0.5, borderaxespad=0.0, alignment="left",
              columnspacing=1.8, handletextpad=0.6)

# Stack three legend blocks; each is placed using the measured height of the previous
# one, so they can never overlap.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()

LEG_TOP = 0.205
GAP = 0.022
blocks = [
    (regime_handles, 3, f"Response regime (n = {len(master):,} transects)"),
    (lrr_handles, 4, "Full-period LRR, 1990\u20132025 (90% CI)"),
    (state_handles, 2, "Epoch cell state"),
]

cursor = LEG_TOP
for handles, ncol, title in blocks:
    lg = fig.legend(handles=handles, loc="upper left",
                    bbox_to_anchor=(AX_L, cursor), ncol=ncol, title=title, **common)
    lg.get_title().set_fontweight("bold")
    lg.get_title().set_fontsize(7.6)
    lg._legend_box.align = "left"
    fig.canvas.draw()
    bb = lg.get_window_extent(renderer).transformed(inv)
    cursor = bb.y0 - GAP

# ==============================================================================
# 13. EXPORT
# ==============================================================================

FIG_NAME = "Fig6_alongshore_response_fingerprint_1990_2025"
PNG_PATH = FIGURE_ROOT / f"{FIG_NAME}.png"
TIFF_PATH = FIGURE_ROOT / f"{FIG_NAME}.tif"
PDF_PATH = FIGURE_ROOT / f"{FIG_NAME}.pdf"
SVG_PATH = FIGURE_ROOT / f"{FIG_NAME}.svg"

save_kw = dict(bbox_inches="tight", facecolor="white", pad_inches=0.08)

fig.savefig(PNG_PATH, dpi=600, **save_kw)

try:
    fig.savefig(TIFF_PATH, dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **save_kw)
except Exception:
    fig.savefig(TIFF_PATH, dpi=600, **save_kw)

fig.savefig(PDF_PATH, dpi=600, **save_kw)
fig.savefig(SVG_PATH, dpi=600, **save_kw)

# ==============================================================================
# 14. QA REPORT
# ==============================================================================

qa_df = pd.DataFrame([
    {"Check": "Transect matching", "Value": len(transects),
     "Status": "PASS" if len(transects) > 0 else "FAIL"},
    {"Check": "Unique spatial chainage", "Value": len(np.unique(centres)),
     "Status": "PASS" if len(np.unique(centres)) == len(centres) else "REVIEW"},
    {"Check": "Missing interval cells", "Value": int(np.sum(status_matrix == "Missing")),
     "Status": "REPORTED"},
    {"Check": "Unresolved interval cells", "Value": int(np.sum(status_matrix == "Unresolved")),
     "Status": "REPORTED"},
    {"Check": "Alongshore coordinate range (km)",
     "Value": float(centres_km.max() - centres_km.min()), "Status": "REPORTED"},
    {"Check": "Robust EPR colour limit (m/year)", "Value": EPR_LIMIT, "Status": "REPORTED"},
    {"Check": "Plotting chainage ties adjusted (1-mm offsets)", "Value": tie_count,
     "Status": "REPORTED"},
])
qa_df.to_csv(QA_ROOT / "Integrated_Fingerprint_Figure_QA.csv", index=False)

# ==============================================================================
# 15. SUMMARY + DISPLAY
# ==============================================================================

print("\n" + "=" * 75)
print("SINGLE-PANEL SHORELINE RESPONSE FIGURE GENERATED")
print("=" * 75)
print("Transects:", len(transects))
print("Spatial ordering: baseline chainage")
print("Time intervals:", len(PERIODS))
print("Projection:", MAP_CRS)

print("\nResponse regime distribution:")
display(pd.DataFrame({
    "Transects": counts,
    "Percentage": (100 * counts / len(master)).round(2),
}))

print("\nFigure QA:")
display(qa_df)

print("\nExported files:")
for path in [TIFF_PATH, PNG_PATH, PDF_PATH, SVG_PATH]:
    print(path, f"({path.stat().st_size / 1024:.1f} KB)")

print("\nOutput directory:", FIGURE_ROOT)
print("=" * 75)
