"""Part A, step 5 - Alongshore continuity of the response regimes (Table 4, Tables S1-S2).

Orders the 1,464 transects along the baseline (DSAS transorder / TCD), splits the
coast into contiguous runs of one regime, and reports run counts, footprints, run-length
statistics and the adjacency of regimes between neighbouring transects.

Inputs : results/regimes/01_tables/01_Transectwise_Integrated_Response_Database.csv (step a1)
         data/dsas/1990-2025/ (transect shapefile: pk_uid, transorder, tcd)
Outputs: results/regimes/05_alongshore_continuity/
           01_Alongshore_Continuous_Runs.csv     (Table S1)
           02_Regime_Continuity_Summary.csv      (Table 4)
           04_Spatial_Transition_Counts.csv      (Table S2), 05 percentages
           other run, boundary and QA tables, a GeoPackage and a diagnostic strip figure

Run from the repository root:  python src/regimes/a5_alongshore_continuity.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, REGIMES_OUT, ROOT  # noqa: E402
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # file output only (no display needed)
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

warnings.filterwarnings("ignore")


# =====================================================================
# 1. PATHS AND SETTINGS
# =====================================================================

RAW = DSAS_DIR

MASTER_FILE = (
    REGIMES_OUT / "01_tables" / "01_Transectwise_Integrated_Response_Database.csv"
)

OUT = REGIMES_OUT / "05_alongshore_continuity"

OUT.mkdir(parents=True, exist_ok=True)

PERIOD = "1990-2025"

EXPECTED_TRANSECTS = 1464

ID_FIELD = "pk_uid"
ORDER_FIELD = "transorder"
CHAINAGE_FIELD = "tcd"

# Diagnostic categories are retained, but not interpreted as
# physical shoreline-response regimes.
DIAGNOSTIC_TERMS = [
    "insufficient temporal coverage",
    "low-signal"
]


# =====================================================================
# 2. HELPER FUNCTIONS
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


def find_exact_shapefile(folder, filename):

    matches = [
        p for p in folder.rglob("*.shp")
        if p.name.lower() == filename.lower()
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected exactly one {filename}, "
            f"but found {len(matches)} in {folder}"
        )

    return matches[0]


def save_csv(df, filename):

    path = OUT / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved:", path)


# =====================================================================
# 3. LOAD AND VALIDATE MASTER DATABASE
# =====================================================================

print("\n" + "=" * 75)
print("STEP 1 — MASTER DATABASE VALIDATION")
print("=" * 75)

master = pd.read_csv(MASTER_FILE)

required_master_fields = [
    "Transect_Key",
    "Response_Regime"
]

missing_fields = [
    c for c in required_master_fields
    if c not in master.columns
]

if missing_fields:

    raise KeyError(
        f"Missing master fields: {missing_fields}"
    )

master["_KEY"] = master["Transect_Key"].map(normalize_id)

if master["_KEY"].isna().any():
    raise ValueError("Null master Transect_Key found.")

if master["_KEY"].duplicated().any():
    raise ValueError("Duplicate master Transect_Key found.")

if master["Response_Regime"].isna().any():
    raise ValueError(
        "Response_Regime contains missing values. "
        "Resolve these before analysis."
    )

master_keys = set(master["_KEY"])

if len(master_keys) != EXPECTED_TRANSECTS:

    raise ValueError(
        f"Expected {EXPECTED_TRANSECTS} master transects; "
        f"found {len(master_keys)}."
    )

print("Master records:", len(master))
print("Unique keys:", len(master_keys))

print("\nExisting response-regime distribution:")
print(
    master["Response_Regime"]
    .value_counts(dropna=False)
    .to_string()
)


# =====================================================================
# 4. LOAD COMMON DSAS TRANSECT GEOMETRY
# =====================================================================

print("\n" + "=" * 75)
print("STEP 2 — DSAS TRANSECT GEOMETRY")
print("=" * 75)

period_folder = RAW / PERIOD

if not period_folder.exists():

    raise FileNotFoundError(
        f"Period folder not found: {period_folder}"
    )

transect_path = find_exact_shapefile(
    period_folder,
    "Transects.shp"
)

transects = gpd.read_file(transect_path)

if transects.crs is None:
    raise ValueError("Transect CRS is missing.")

if ID_FIELD not in transects.columns:
    raise KeyError(f"{ID_FIELD} missing from transect layer.")

if ORDER_FIELD not in transects.columns:
    raise KeyError(f"{ORDER_FIELD} missing from transect layer.")

if CHAINAGE_FIELD not in transects.columns:
    raise KeyError(f"{CHAINAGE_FIELD} missing from transect layer.")

transects["_KEY"] = transects[ID_FIELD].map(normalize_id)

if transects["_KEY"].duplicated().any():
    raise ValueError("Duplicate DSAS transect IDs found.")

shapefile_keys = set(transects["_KEY"])

unmatched_ids = sorted(shapefile_keys - master_keys)
missing_ids = sorted(master_keys - shapefile_keys)

print("Original shapefile features:", len(transects))
print("Unmatched shapefile IDs:", unmatched_ids)
print("Master IDs missing from shapefile:", missing_ids)

# Exclude the unmatched feature(s) by matching the master database.
transects = transects[
    transects["_KEY"].isin(master_keys)
].copy()

if len(transects) != EXPECTED_TRANSECTS:

    raise ValueError(
        f"Expected {EXPECTED_TRANSECTS} matched transects; "
        f"found {len(transects)}."
    )

if set(transects["_KEY"]) != master_keys:
    raise ValueError("Transect and master key sets do not match.")

print("Final matched transects:", len(transects))
print("CRS:", transects.crs)


# =====================================================================
# 5. MERGE RESPONSE REGIMES
# =====================================================================

print("\n" + "=" * 75)
print("STEP 3 — MASTER ATTRIBUTE JOIN")
print("=" * 75)

gdf = transects.merge(
    master,
    on="_KEY",
    how="inner",
    validate="one_to_one",
    suffixes=("", "_master")
)

if len(gdf) != EXPECTED_TRANSECTS:
    raise ValueError("Master-geometry merge changed the row count.")

# Convert spatial-order fields to numeric.
gdf[CHAINAGE_FIELD] = pd.to_numeric(
    gdf[CHAINAGE_FIELD],
    errors="coerce"
)

gdf[ORDER_FIELD] = pd.to_numeric(
    gdf[ORDER_FIELD],
    errors="coerce"
)

if gdf[CHAINAGE_FIELD].isna().any():
    raise ValueError("Null or non-numeric TCD values found.")

if gdf[ORDER_FIELD].isna().any():
    raise ValueError("Null or non-numeric transorder values found.")

if not np.isfinite(
    gdf[CHAINAGE_FIELD].to_numpy(dtype=float)
).all():
    raise ValueError("Invalid infinite TCD values found.")

# TCD must uniquely identify positions in this transect sequence.
if gdf[CHAINAGE_FIELD].duplicated().any():
    raise ValueError(
        "Duplicate TCD values found. Alongshore ordering is ambiguous."
    )

# Sort using DSAS alongshore chainage.
gdf = gdf.sort_values(
    CHAINAGE_FIELD,
    ascending=True
).reset_index(drop=True)

print("Sorted transects:", len(gdf))
print("First TCD:", gdf[CHAINAGE_FIELD].iloc[0])
print("Last TCD:", gdf[CHAINAGE_FIELD].iloc[-1])


# =====================================================================
# 6. VALIDATE ALONGSHORE ORDER AND SPACING
# =====================================================================

print("\n" + "=" * 75)
print("STEP 4 — ALONGSHORE ORDER QA")
print("=" * 75)

tcd = gdf[CHAINAGE_FIELD].to_numpy(dtype=float)

transorder = gdf[ORDER_FIELD].to_numpy(dtype=float)

tcd_gaps = np.diff(tcd)

order_steps = np.diff(transorder)

if len(tcd_gaps) == 0 or np.any(tcd_gaps <= 0):
    raise ValueError("TCD must increase strictly after sorting.")

# Transorder should progress monotonically along the baseline.
order_increasing = np.all(order_steps > 0)
order_decreasing = np.all(order_steps < 0)

if not (order_increasing or order_decreasing):

    raise ValueError(
        "TCD order and DSAS transorder do not agree monotonically. "
        "Do not interpret the run analysis until this is resolved."
    )

# A break is introduced only when consecutive DSAS order values
# are missing. No arbitrary distance threshold is used to create runs.
order_adjacency_breaks = (
    np.abs(order_steps) != 1
)

break_before = np.zeros(len(gdf), dtype=bool)

break_before[1:] = order_adjacency_breaks

median_spacing = float(np.median(tcd_gaps))

q1, q3 = np.percentile(tcd_gaps, [25, 75])

iqr = q3 - q1

tukey_upper_fence = q3 + 1.5 * iqr

spacing_outlier_mask = tcd_gaps > tukey_upper_fence

print("Transorder direction:",
      "Increasing" if order_increasing else "Decreasing")

print("Median TCD spacing (m):", round(median_spacing, 3))
print("Minimum TCD spacing (m):", round(tcd_gaps.min(), 3))
print("Maximum TCD spacing (m):", round(tcd_gaps.max(), 3))
print("TCD spacing IQR (m):", round(iqr, 3))

print("Nonconsecutive transorder gaps:",
      int(order_adjacency_breaks.sum()))

print("TCD spacing outliers (Tukey diagnostic only):",
      int(spacing_outlier_mask.sum()))

# TCD spacing outliers are reported, not silently treated as
# geographic boundaries. They require inspection if substantial.
spacing_outlier_report = pd.DataFrame({
    "Left_Transect_Key": gdf["Transect_Key"].iloc[:-1].to_numpy()[
        spacing_outlier_mask
    ],
    "Right_Transect_Key": gdf["Transect_Key"].iloc[1:].to_numpy()[
        spacing_outlier_mask
    ],
    "Left_TCD_m": tcd[:-1][spacing_outlier_mask],
    "Right_TCD_m": tcd[1:][spacing_outlier_mask],
    "TCD_Gap_m": tcd_gaps[spacing_outlier_mask]
})

save_csv(
    spacing_outlier_report,
    "QA_TCD_Spacing_Outliers.csv"
)


# =====================================================================
# 7. CREATE ALONGSHORE CELL BOUNDARIES
# =====================================================================

print("\n" + "=" * 75)
print("STEP 5 — ALONGSHORE SUPPORT BOUNDARIES")
print("=" * 75)

n = len(gdf)

left_edges = np.zeros(n, dtype=float)
right_edges = np.zeros(n, dtype=float)

# End-point support uses half the median sampling interval.
left_edges[0] = tcd[0] - median_spacing / 2
right_edges[-1] = tcd[-1] + median_spacing / 2

# Adjacent transects share a midpoint boundary.
for i in range(1, n):

    if break_before[i]:

        gap = tcd[i] - tcd[i - 1]

        # For a missing DSAS sequence position, do not allocate
        # an excessive unobserved interval to either run.
        if gap > median_spacing:

            right_edges[i - 1] = (
                tcd[i - 1] + median_spacing / 2
            )

            left_edges[i] = (
                tcd[i] - median_spacing / 2
            )

        else:

            midpoint = (tcd[i - 1] + tcd[i]) / 2

            right_edges[i - 1] = midpoint
            left_edges[i] = midpoint

    else:

        midpoint = (tcd[i - 1] + tcd[i]) / 2

        right_edges[i - 1] = midpoint
        left_edges[i] = midpoint

cell_widths = right_edges - left_edges

if np.any(cell_widths <= 0):
    raise ValueError("Non-positive alongshore support width found.")

gdf["Alongshore_Left_Edge_m"] = left_edges
gdf["Alongshore_Right_Edge_m"] = right_edges
gdf["Alongshore_Support_m"] = cell_widths

gdf["Break_Before"] = break_before

print("Valid alongshore support cells:", len(cell_widths))
print("Total represented support (km):",
      round(cell_widths.sum() / 1000, 3))


# =====================================================================
# 8. IDENTIFY CONTIGUOUS RESPONSE RUNS
# =====================================================================

print("\n" + "=" * 75)
print("STEP 6 — CONTIGUOUS RESPONSE RUNS")
print("=" * 75)

regimes = (
    gdf["Response_Regime"]
    .astype(str)
    .str.strip()
    .to_numpy()
)

if np.any(regimes == ""):
    raise ValueError("Empty response-regime label found.")

run_ids = np.empty(n, dtype=object)

run_records = []

run_start = 0
run_number = 0

def create_run(start, end):

    global run_number

    run_number += 1

    run_id = f"RUN_{run_number:04d}"

    label = regimes[start]

    count = end - start + 1

    footprint_m = (
        right_edges[end] - left_edges[start]
    )

    span_m = tcd[end] - tcd[start]

    within_gaps = (
        np.diff(tcd[start:end + 1])
        if count > 1
        else np.array([], dtype=float)
    )

    is_diagnostic = any(
        term in label.lower()
        for term in DIAGNOSTIC_TERMS
    )

    run_ids[start:end + 1] = run_id

    run_records.append({

        "Run_ID": run_id,

        "Response_Regime": label,

        "Regime_Type": (
            "Coverage / low-signal class"
            if is_diagnostic
            else "Directional shoreline-response regime"
        ),

        "Start_Transect_Key":
            gdf["Transect_Key"].iloc[start],

        "End_Transect_Key":
            gdf["Transect_Key"].iloc[end],

        "Start_Transorder":
            gdf[ORDER_FIELD].iloc[start],

        "End_Transorder":
            gdf[ORDER_FIELD].iloc[end],

        "Start_TCD_m": tcd[start],

        "End_TCD_m": tcd[end],

        "Chainage_Span_km": span_m / 1000,

        "Alongshore_Footprint_km": footprint_m / 1000,

        "Transect_Count": count,

        "Median_Internal_Gap_m": (
            float(np.median(within_gaps))
            if len(within_gaps)
            else np.nan
        ),

        "Maximum_Internal_Gap_m": (
            float(np.max(within_gaps))
            if len(within_gaps)
            else np.nan
        )
    })


for i in range(1, n):

    regime_changed = regimes[i] != regimes[i - 1]

    sequence_disconnected = break_before[i]

    if regime_changed or sequence_disconnected:

        create_run(run_start, i - 1)

        run_start = i


# Final run
create_run(run_start, n - 1)

runs = pd.DataFrame(run_records)

gdf["Run_ID"] = run_ids

if runs["Transect_Count"].sum() != EXPECTED_TRANSECTS:

    raise ValueError(
        "Run allocation does not sum to the master transect count."
    )

if runs["Run_ID"].nunique() != len(runs):
    raise ValueError("Duplicate Run_ID found.")

print("Total contiguous runs:", len(runs))

print("\nFirst 15 runs:")
print(
    runs[
        [
            "Run_ID",
            "Response_Regime",
            "Transect_Count",
            "Alongshore_Footprint_km"
        ]
    ].head(15).to_string(index=False)
)


# =====================================================================
# 9. REGIME-WISE CONTINUITY SUMMARY
# =====================================================================

print("\n" + "=" * 75)
print("STEP 7 — REGIME-WISE CONTINUITY SUMMARY")
print("=" * 75)

summary_records = []

for regime in pd.unique(regimes):

    subset = runs[
        runs["Response_Regime"] == regime
    ].copy()

    lengths = subset["Alongshore_Footprint_km"].to_numpy()

    transect_count = int(subset["Transect_Count"].sum())

    is_diagnostic = any(
        term in regime.lower()
        for term in DIAGNOSTIC_TERMS
    )

    summary_records.append({

        "Response_Regime": regime,

        "Regime_Type": (
            "Coverage / low-signal class"
            if is_diagnostic
            else "Directional shoreline-response regime"
        ),

        "Number_of_Continuous_Runs": len(subset),

        "Total_Transects": transect_count,

        "Total_Alongshore_Footprint_km": lengths.sum(),

        "Median_Run_Length_km": np.median(lengths),

        "Mean_Run_Length_km": np.mean(lengths),

        "Run_Length_Q1_km": np.percentile(lengths, 25),

        "Run_Length_Q3_km": np.percentile(lengths, 75),

        "Longest_Continuous_Run_km": np.max(lengths),

        "Transects_in_Longest_Run": int(
            subset.loc[
                subset["Alongshore_Footprint_km"].idxmax(),
                "Transect_Count"
            ]
        ),

        "Single_Transect_Run_Count": int(
            (subset["Transect_Count"] == 1).sum()
        )
    })

summary = pd.DataFrame(summary_records)

# Preserve the order in which regimes occur along the coastline.
summary["Alongshore_Order"] = summary["Response_Regime"].map(
    {r: i for i, r in enumerate(pd.unique(regimes))}
)

summary = (
    summary
    .sort_values("Alongshore_Order")
    .drop(columns="Alongshore_Order")
    .reset_index(drop=True)
)

print(summary.to_string(index=False))


# =====================================================================
# 10. SPATIAL ADJACENCY TRANSITION MATRIX
# =====================================================================

print("\n" + "=" * 75)
print("STEP 8 — ALONGSHORE ADJACENT-REGIME TRANSITIONS")
print("=" * 75)

# This is a spatial adjacency matrix, NOT the temporal transition matrix
# already calculated in the manuscript.

regime_order = list(pd.unique(regimes))

pair_records = []

for i in range(1, n):

    if break_before[i]:
        continue

    left_regime = regimes[i - 1]
    right_regime = regimes[i]

    pair_records.append({

        "Left_Regime": left_regime,

        "Right_Regime": right_regime,

        "Left_Transect_Key":
            gdf["Transect_Key"].iloc[i - 1],

        "Right_Transect_Key":
            gdf["Transect_Key"].iloc[i],

        "Boundary_TCD_m": (
            tcd[i - 1] + tcd[i]
        ) / 2,

        "Adjacent_TCD_Gap_m": (
            tcd[i] - tcd[i - 1]
        ),

        "Regime_Changed": (
            left_regime != right_regime
        )
    })

spatial_pairs = pd.DataFrame(pair_records)

if spatial_pairs.empty:

    raise ValueError(
        "No valid adjacent transect pairs available."
    )

transition_counts = pd.crosstab(
    spatial_pairs["Left_Regime"],
    spatial_pairs["Right_Regime"]
).reindex(
    index=regime_order,
    columns=regime_order,
    fill_value=0
)

transition_percent = (
    transition_counts.div(
        transition_counts.sum(axis=1).replace(0, np.nan),
        axis=0
    ) * 100
)

print("\nAdjacent-regime transition counts:")
print(transition_counts)

print("\nRow-normalized spatial transition percentages:")
print(transition_percent.round(2))

print(
    "\nAdjacent regime changes:",
    int(spatial_pairs["Regime_Changed"].sum())
)

# Physical-regime-only matrix:
# diagnostic/coverage categories are excluded from this additional table.
physical_regimes = [
    r for r in regime_order
    if not any(
        term in r.lower()
        for term in DIAGNOSTIC_TERMS
    )
]

physical_pairs = spatial_pairs[
    spatial_pairs["Left_Regime"].isin(physical_regimes)
    & spatial_pairs["Right_Regime"].isin(physical_regimes)
].copy()

if not physical_pairs.empty:

    physical_transition_counts = pd.crosstab(
        physical_pairs["Left_Regime"],
        physical_pairs["Right_Regime"]
    ).reindex(
        index=physical_regimes,
        columns=physical_regimes,
        fill_value=0
    )

else:

    physical_transition_counts = pd.DataFrame(
        0,
        index=physical_regimes,
        columns=physical_regimes
    )


# =====================================================================
# 11. IDENTIFY REGIME BOUNDARIES
# =====================================================================

print("\n" + "=" * 75)
print("STEP 9 — ALONGSHORE REGIME BOUNDARIES")
print("=" * 75)

boundaries = spatial_pairs[
    spatial_pairs["Regime_Changed"]
].copy()

boundaries["Boundary_ID"] = [
    f"BOUNDARY_{i:04d}"
    for i in range(1, len(boundaries) + 1)
]

print("Number of regime boundaries:", len(boundaries))

if len(boundaries) > 0:

    print(
        boundaries[
            [
                "Boundary_ID",
                "Left_Regime",
                "Right_Regime",
                "Boundary_TCD_m"
            ]
        ].head(20).to_string(index=False)
    )


# =====================================================================
# 12. EXPORT TABLES
# =====================================================================

print("\n" + "=" * 75)
print("STEP 10 — EXPORT TABLES")
print("=" * 75)

save_csv(
    runs,
    "01_Alongshore_Continuous_Runs.csv"
)

save_csv(
    summary,
    "02_Regime_Continuity_Summary.csv"
)

save_csv(
    spatial_pairs,
    "03_Alongshore_Adjacent_Regime_Pairs.csv"
)

save_csv(
    transition_counts.reset_index(),
    "04_Spatial_Transition_Counts.csv"
)

save_csv(
    transition_percent.reset_index(),
    "05_Spatial_Transition_Percentages.csv"
)

save_csv(
    physical_transition_counts.reset_index(),
    "06_Physical_Regime_Transition_Counts.csv"
)

save_csv(
    boundaries,
    "07_Alongshore_Regime_Boundaries.csv"
)

# Transect-level assignment.
gdf["Alongshore_Position_Index"] = np.arange(1, len(gdf) + 1)

transect_output = gdf.drop(columns=["_KEY"], errors="ignore")

save_csv(
    pd.DataFrame(transect_output.drop(columns="geometry")),
    "08_Transectwise_Run_Assignment.csv"
)


# =====================================================================
# 13. PUBLICATION-QUALITY ALONGSHORE CONTINUITY FIGURE
# =====================================================================

print("\n" + "=" * 75)
print("STEP 11 — ALONGSHORE CONTINUITY FIGURE")
print("=" * 75)

fig, ax = plt.subplots(figsize=(15, 3.6))

# Stable palette in alongshore order.
palette = plt.get_cmap("tab10")

color_by_regime = {
    regime: palette(i % 10)
    for i, regime in enumerate(regime_order)
}

# Draw each continuous run as a separate alongshore patch.
for _, row in runs.iterrows():

    start_index = int(
        gdf.index[
            gdf["Run_ID"] == row["Run_ID"]
        ][0]
    )

    end_index = int(
        gdf.index[
            gdf["Run_ID"] == row["Run_ID"]
        ][-1]
    )

    x_start = left_edges[start_index]

    x_end = right_edges[end_index]

    width = x_end - x_start

    ax.broken_barh(
        [(x_start, width)],
        (0.25, 0.5),
        facecolors=color_by_regime[row["Response_Regime"]],
        edgecolors="white",
        linewidth=0.25
    )

# Show missing sequence breaks, if any.
for i in range(1, n):

    if break_before[i]:

        ax.axvline(
            (tcd[i - 1] + tcd[i]) / 2,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.8
        )

ax.set_ylim(0, 1)

ax.set_yticks([])

ax.set_xlabel(
    "DSAS alongshore chainage (km; increasing TCD)",
    fontsize=11
)

ax.set_title(
    "Alongshore Continuity of Multi-Interval Shoreline Response Regimes",
    fontsize=13,
    fontweight="bold",
    pad=14
)

ax.set_xlim(
    left_edges[0],
    right_edges[-1]
)

ax.set_xticks(
    np.linspace(
        left_edges[0],
        right_edges[-1],
        8
    )
)

ax.set_xticklabels([
    f"{x / 1000:.1f}"
    for x in ax.get_xticks()
])

handles = [
    Patch(
        facecolor=color_by_regime[r],
        label=r
    )
    for r in regime_order
]

ax.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.30),
    ncol=3,
    frameon=False,
    fontsize=8.5
)

ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

ax.grid(
    axis="x",
    linestyle=":",
    linewidth=0.5,
    alpha=0.35
)

plt.tight_layout()

figure_base = OUT / "09_Alongshore_Continuity_Fingerprint"

plt.savefig(
    str(figure_base) + ".png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    str(figure_base) + ".tif",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    str(figure_base) + ".pdf",
    bbox_inches="tight"
)



# =====================================================================
# 14. EXPORT ENRICHED GEOPACKAGE
# =====================================================================

print("\n" + "=" * 75)
print("STEP 12 — GEOPACKAGE EXPORT")
print("=" * 75)

gpkg_path = OUT / "Alongshore_Continuity_Transects.gpkg"

if gpkg_path.exists():
    gpkg_path.unlink()

transect_output.to_file(
    gpkg_path,
    layer="transects_with_run_id",
    driver="GPKG"
)

print("GeoPackage saved:", gpkg_path)


# =====================================================================
# 15. METHOD AND QA REPORT
# =====================================================================

diagnostic_classes = [
    r for r in regime_order
    if any(
        term in r.lower()
        for term in DIAGNOSTIC_TERMS
    )
]

method_report = f"""
ALONGSHORE CONTINUITY AND RUN-LENGTH ANALYSIS
Study period: 1990-2025

INPUT DATA
--------------------------------------------------
Master database: {os.path.relpath(MASTER_FILE, ROOT)}
Transect geometry: {os.path.relpath(transect_path, ROOT)}

Master-matched transects: {len(gdf)}
Excluded unmatched IDs: {unmatched_ids}

SPATIAL ORDER
--------------------------------------------------
Ordering field: {CHAINAGE_FIELD}
Sequence validation field: {ORDER_FIELD}
Median TCD spacing (m): {median_spacing:.4f}
Minimum TCD spacing (m): {tcd_gaps.min():.4f}
Maximum TCD spacing (m): {tcd_gaps.max():.4f}

Nonconsecutive DSAS order gaps: {int(order_adjacency_breaks.sum())}
TCD spacing outliers under Tukey diagnostic: {int(spacing_outlier_mask.sum())}

RUN DEFINITION
--------------------------------------------------
A run is a maximal sequence of adjacent transects sharing
the same existing Response_Regime label.

A run ends when the response-regime label changes or when
a missing DSAS transorder position interrupts adjacency.

The TCD spacing outlier diagnostic is reported separately;
it is not automatically used to create a run boundary.

Alongshore run footprint is measured using midpoint-based
transect support boundaries. Domain-edge support uses half
the median TCD sampling interval.

No new response index or manually imposed coastal segment
has been introduced.

INTERPRETATION
--------------------------------------------------
Coverage/low-signal categories:
{diagnostic_classes}

These categories are retained for completeness but should
not be interpreted as physical geomorphic response regimes.

The analysis is descriptive. It does not establish causal
drivers or statistical hotspot significance.

TOTAL RUNS: {len(runs)}
TOTAL TRANSECTS: {len(gdf)}
TOTAL REPRESENTED SUPPORT (km): {cell_widths.sum()/1000:.4f}

OUTPUT FOLDER
--------------------------------------------------
{os.path.relpath(OUT, ROOT)}
"""

report_path = OUT / "10_Method_and_QA_Report.txt"

report_path.write_text(
    method_report,
    encoding="utf-8"
)


# =====================================================================
# 16. FINAL QA ASSERTIONS
# =====================================================================

print("\n" + "=" * 75)
print("FINAL QUALITY CONTROL")
print("=" * 75)

assert len(gdf) == EXPECTED_TRANSECTS

assert runs["Transect_Count"].sum() == EXPECTED_TRANSECTS

assert gdf["Run_ID"].notna().all()

assert gdf["Response_Regime"].notna().all()

assert runs["Run_ID"].is_unique

assert (
    summary["Total_Transects"].sum()
    == EXPECTED_TRANSECTS
)

print("Master-matched transects:", len(gdf))
print("Unmatched transect excluded:", unmatched_ids)
print("Number of continuous runs:", len(runs))
print("Number of response regimes:", len(regime_order))
print("Number of alongshore regime boundaries:", len(boundaries))

print("\nRegime-wise run summary:")
print(
    summary[
        [
            "Response_Regime",
            "Number_of_Continuous_Runs",
            "Longest_Continuous_Run_km",
            "Median_Run_Length_km"
        ]
    ].to_string(index=False)
)

print("\nALL QA ASSERTIONS PASSED.")

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nANALYSIS COMPLETED SUCCESSFULLY.")
