"""Part A, step 1 - Uncertainty-screened shoreline states and multi-interval response regimes.

Reads the seven 5-year DSAS 6.1 runs (1990-1995 ... 2020-2025) and the full-period
run (1990-2025), classifies every interval of every transect as erosion, accretion or
unresolved (|EPR| <= EPRunc, 10 m positional uncertainty, 90% confidence), derives the
cumulative displacement metrics (CED, CAD, NCD, GSM, OI, RFI) and assigns each of the
1,464 transects to one response regime.

Inputs : data/dsas/            (DSAS 6.1 rate and intersect tables, transect shapefile)
Outputs: results/regimes/01_tables/
           01_Transectwise_Integrated_Response_Database.csv  (input to steps a2-a6)
           02_Integrated_Response_Regime_Summary.csv          (Table 3)
           03_Interval_Wise_Statistics.csv                    (Table 2)
           04_Adjacent_Interval_Transition_Statistics.csv     (Fig. 5)
           05-06 threshold sensitivity and LRR discordance; Excel workbook of all tables
         results/regimes/02_quality_assurance/, 03_methodology/  (input and geometry audits)

Run from the repository root:  python src/regimes/a1_response_regime_database.py
"""
import re
import math
import warnings
from datetime import datetime

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, REGIMES_OUT, ROOT, ensure  # noqa: E402

warnings.filterwarnings("ignore")


import numpy as np
import pandas as pd
import geopandas as gpd

display = print  # console output of summary tables
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

INPUT_ROOT = DSAS_DIR

if not INPUT_ROOT.exists():
    raise FileNotFoundError(
        f"DSAS input folder not found: {INPUT_ROOT}"
    )

OUTPUT_ROOT = ensure(REGIMES_OUT)

TABLE_DIR = OUTPUT_ROOT / "01_tables"
AUDIT_DIR = OUTPUT_ROOT / "02_quality_assurance"
REPORT_DIR = OUTPUT_ROOT / "03_methodology"

for folder in [TABLE_DIR, AUDIT_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# DSAS settings used for every run (Section 3 of the manuscript)
SHORELINE_UNCERTAINTY_M = 10.0
CONFIDENCE_LEVEL = 90

INTERVALS = [
    (1990, 1995),
    (1995, 2000),
    (2000, 2005),
    (2005, 2010),
    (2010, 2015),
    (2015, 2020),
    (2020, 2025)
]

FULL_PERIOD = (1990, 2025)

INTERVAL_YEARS = 5

PERSISTENCE_THRESHOLDS = [0.60, 0.70, 0.80]

MIN_VALID_INTERVALS = 5

MIN_DIRECTIONAL_INTERVALS = 4

# A transect requires at least two significant intervals
# in each direction to be classified as oscillatory.
MIN_EVENTS_EACH_DIRECTION = 2

# Derived directional dominance threshold.
# This is an operational classification parameter, not
# a confidence level or significance test.
DOMINANCE_THRESHOLD = 0.20

# Geometry comparison settings
GEOMETRY_P95_TOLERANCE_M = 5.0
MIN_GEOMETRY_OVERLAP = 0.95

TARGET_CRS = "EPSG:32646"  # WGS 84 / UTM zone 46N, CRS of all DSAS inputs

# Expected EPR uncertainty for 10 m uncertainty at
# both ends of a five-year interval.
THEORETICAL_EPRUNC = (
    math.sqrt(10.0**2 + 10.0**2) / INTERVAL_YEARS
)

print("=" * 78)
print("ADVANCED DSAS SHORELINE RESPONSE REGIME ANALYSIS")
print("=" * 78)

print("Input:", INPUT_ROOT)
print("Output:", OUTPUT_ROOT)
print("Shoreline uncertainty:", SHORELINE_UNCERTAINTY_M, "m")
print("Confidence level:", CONFIDENCE_LEVEL, "%")
print("Expected five-year EPRunc:", round(THEORETICAL_EPRUNC, 4), "m/yr")
print("Number of intervals:", len(INTERVALS))


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================

def norm(value):
    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(value).upper()
    )


def normalise_id(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    try:
        number = float(value)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except Exception:
        pass

    return value


def numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def find_column(df, aliases):

    lookup = {
        norm(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = norm(alias)

        if key in lookup:
            return lookup[key]

    return None


def find_id_column(df):

    aliases = [
        "TransectID",
        "Transect_ID",
        "Transect Id",
        "TransOrder",
        "TransectOrder",
        "Transect",
        "ID",
        "OBJECTID"
    ]

    return find_column(df, aliases)


def find_epr_column(df):

    exact = find_column(
        df,
        ["EPR", "EPR_m_yr"]
    )

    if exact is not None:
        return exact

    for col in df.columns:

        name = norm(col)

        if (
            name.startswith("EPR")
            and "UNC" not in name
            and "MIN" not in name
            and "MAX" not in name
            and "CONF" not in name
        ):
            return col

    return None


def find_unc_column(df):

    return find_column(
        df,
        [
            "EPRunc",
            "EPR_unc",
            "EPRuncertainty",
            "EPR_Uncertainty"
        ]
    )


def find_rate_ci_column(df, prefix, confidence):

    candidates = [
        f"{prefix}{confidence}",
        f"{prefix}_{confidence}",
        f"{prefix} {confidence}",
        prefix
    ]

    return find_column(df, candidates)


def read_csv(path):

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]:

        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False
            )

        except Exception:
            continue

    raise ValueError(
        f"Unable to read CSV: {path}"
    )


def make_key(df, id_col):

    key = df[id_col].apply(normalise_id)

    if key.isna().any():
        raise ValueError(
            f"Missing transect identifiers in {id_col}"
        )

    if key.duplicated().any():

        baseline_col = find_column(
            df,
            ["BaselineID", "Baseline_ID", "Baseline Id"]
        )

        if baseline_col is None:
            raise ValueError(
                "Duplicate transect IDs detected without "
                "a usable BaselineID field. Do not average "
                "or merge these records automatically."
            )

        key = (
            df[baseline_col].astype(str)
            + "::"
            + key.astype(str)
        )

    if key.duplicated().any():

        raise ValueError(
            "Non-unique composite transect key detected."
        )

    return key


# =============================================================================
# 4. AUTOMATIC FILE DISCOVERY
# =============================================================================

def locate_csv(start, end, file_type="rates"):

    period = f"{start}-{end}"
    period_underscore = f"{start}_{end}"

    candidates = []

    for path in INPUT_ROOT.rglob("*.csv"):

        if file_type.lower() not in path.stem.lower():
            continue

        path_text = str(path).replace("_", "-")

        in_period = period in path_text

        filename_match = (
            period_underscore in path.stem
        )

        if in_period or filename_match:
            candidates.append(path)

    if not candidates:

        raise FileNotFoundError(
            f"Cannot locate {file_type} CSV for {period}"
        )

    def score(path):

        score_value = 0

        parts = [x.lower() for x in path.parts]

        if "csv" in parts:
            score_value += 100

        if "dsas_temp" not in path.as_posix().lower():
            score_value += 30

        if period_underscore in path.stem:
            score_value += 50

        return score_value

    return sorted(
        candidates,
        key=score,
        reverse=True
    )[0]


def locate_transect_shapefile(start, end):

    period = f"{start}-{end}"

    candidates = [
        p for p in INPUT_ROOT.rglob("Transects.shp")
        if period in str(p).replace("_", "-")
    ]

    if not candidates:
        return None

    return candidates[0]


# =============================================================================
# 5. READ INTERVAL RATE FILES
# =============================================================================

interval_frames = []

input_audit = []

for start, end in INTERVALS:

    period = f"{start}_{end}"

    csv_path = locate_csv(
        start,
        end,
        "rates"
    )

    df = read_csv(csv_path)

    id_col = find_id_column(df)
    epr_col = find_epr_column(df)
    unc_col = find_unc_column(df)

    nsm_col = find_column(
        df,
        ["NSM"]
    )

    if id_col is None:
        raise ValueError(
            f"Transect ID not found: {csv_path}"
        )

    if epr_col is None:
        raise ValueError(
            f"EPR field not found: {csv_path}"
        )

    if unc_col is None:
        raise ValueError(
            f"EPRunc not found: {csv_path}. "
            "This pipeline requires the DSAS uncertainty output."
        )

    frame = pd.DataFrame()

    frame["Transect_Key"] = make_key(
        df,
        id_col
    )

    frame["EPR"] = numeric(df[epr_col])

    frame["EPRunc"] = numeric(df[unc_col])

    if nsm_col is not None:
        frame["DSAS_NSM"] = numeric(df[nsm_col])
    else:
        frame["DSAS_NSM"] = np.nan

    frame["Calculated_Displacement_m"] = (
        frame["EPR"] * (end - start)
    )

    frame["Interval"] = period

    frame["Start_Year"] = start

    frame["End_Year"] = end

    frame["Duration_Years"] = end - start

    frame["Source_File"] = str(Path(csv_path).relative_to(ROOT))

    if frame["Transect_Key"].duplicated().any():
        raise ValueError(
            f"Duplicate keys found in interval {period}"
        )

    if (frame["EPRunc"].dropna() < 0).any():
        raise ValueError(
            f"Negative EPRunc found in {period}"
        )

    # Verify NSM consistency with EPR × interval duration.
    both = frame.dropna(
        subset=[
            "DSAS_NSM",
            "Calculated_Displacement_m"
        ]
    )

    if len(both):

        frame["NSM_EPR_Difference_m"] = (
            frame["DSAS_NSM"] -
            frame["Calculated_Displacement_m"]
        )

    else:
        frame["NSM_EPR_Difference_m"] = np.nan

    interval_frames.append(frame)

    input_audit.append({

        "Period": period,

        "Source_File": str(Path(csv_path).relative_to(ROOT)),

        "ID_Field": id_col,

        "EPR_Field": epr_col,

        "EPRunc_Field": unc_col,

        "NSM_Field": nsm_col,

        "Input_Transects": len(frame),

        "Valid_EPR": int(frame["EPR"].notna().sum()),

        "Valid_EPRunc": int(frame["EPRunc"].notna().sum()),

        "Median_EPRunc": frame["EPRunc"].median(),

        "Expected_EPRunc": THEORETICAL_EPRUNC,

        "Median_NSM_EPR_Difference_m": (
            frame["NSM_EPR_Difference_m"].abs().median()
        )

    })

    print(
        f"Loaded {period}: {len(frame):,} transects | "
        f"Median EPRunc: {frame['EPRunc'].median():.4f}"
    )


# =============================================================================
# 6. CREATE TRANSECT-WISE WIDE DATASET
# =============================================================================

master = None

for frame in interval_frames:

    period = frame["Interval"].iloc[0]

    subset = frame[
        [
            "Transect_Key",
            "EPR",
            "EPRunc",
            "Calculated_Displacement_m",
            "DSAS_NSM",
            "NSM_EPR_Difference_m"
        ]
    ].copy()

    subset = subset.rename(
        columns={
            "EPR": f"EPR_{period}",
            "EPRunc": f"EPRunc_{period}",
            "Calculated_Displacement_m": f"Disp_{period}",
            "DSAS_NSM": f"NSM_{period}",
            "NSM_EPR_Difference_m": f"NSM_Diff_{period}"
        }
    )

    if master is None:
        master = subset
    else:
        master = master.merge(
            subset,
            on="Transect_Key",
            how="outer",
            validate="one_to_one"
        )

master = master.sort_values(
    "Transect_Key"
).reset_index(drop=True)

print("\nUnique transects in interval union:", len(master))


# =============================================================================
# 7. LOAD FULL-PERIOD DSAS STATISTICS
# =============================================================================

full_start, full_end = FULL_PERIOD

full_path = locate_csv(
    full_start,
    full_end,
    "rates"
)

full_df = read_csv(full_path)

full_id_col = find_id_column(full_df)

if full_id_col is None:
    raise ValueError(
        "Full-period transect ID field not found."
    )

full_data = pd.DataFrame()

full_data["Transect_Key"] = make_key(
    full_df,
    full_id_col
)

full_lrr_col = find_column(
    full_df,
    ["LRR"]
)

full_lci_col = find_rate_ci_column(
    full_df,
    "LCI",
    CONFIDENCE_LEVEL
)

full_wlr_col = find_column(
    full_df,
    ["WLR"]
)

full_wci_col = find_rate_ci_column(
    full_df,
    "WCI",
    CONFIDENCE_LEVEL
)

full_lr2_col = find_column(
    full_df,
    ["LR2"]
)

full_wr2_col = find_column(
    full_df,
    ["WR2"]
)

full_nsm_col = find_column(
    full_df,
    ["NSM"]
)

full_epr_col = find_epr_column(full_df)

full_sce_col = find_column(
    full_df,
    ["SCE"]
)


def get_numeric_column(df, col):

    if col is None:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float
        )

    return numeric(df[col])


full_data["LongTerm_LRR"] = get_numeric_column(
    full_df,
    full_lrr_col
)

full_data["LongTerm_LCI90"] = get_numeric_column(
    full_df,
    full_lci_col
)

full_data["LongTerm_WLR"] = get_numeric_column(
    full_df,
    full_wlr_col
)

full_data["LongTerm_WCI90"] = get_numeric_column(
    full_df,
    full_wci_col
)

full_data["LongTerm_LR2"] = get_numeric_column(
    full_df,
    full_lr2_col
)

full_data["LongTerm_WR2"] = get_numeric_column(
    full_df,
    full_wr2_col
)

full_data["LongTerm_NSM"] = get_numeric_column(
    full_df,
    full_nsm_col
)

full_data["LongTerm_EPR"] = get_numeric_column(
    full_df,
    full_epr_col
)

full_data["LongTerm_SCE"] = get_numeric_column(
    full_df,
    full_sce_col
)

if full_data["Transect_Key"].duplicated().any():
    raise ValueError(
        "Duplicate transect keys in full-period dataset."
    )

master = master.merge(
    full_data,
    on="Transect_Key",
    how="left",
    validate="one_to_one"
)

print("\nFull-period file:", full_path)
print("LRR field:", full_lrr_col)
print("90% LCI field:", full_lci_col)
print("WLR field:", full_wlr_col)
print("90% WCI field:", full_wci_col)


# =============================================================================
# 8. UNCERTAINTY-SCREENED DIRECTIONAL CLASSIFICATION
# =============================================================================

periods = [
    f"{a}_{b}"
    for a, b in INTERVALS
]

status_columns = []

for period in periods:

    epr = master[f"EPR_{period}"]

    unc = master[f"EPRunc_{period}"]

    status = pd.Series(
        "Missing",
        index=master.index,
        dtype="object"
    )

    valid = (
        epr.notna()
        & unc.notna()
        & (unc >= 0)
    )

    status.loc[valid] = "Unresolved"

    status.loc[
        valid & (epr < -unc)
    ] = "Erosion"

    status.loc[
        valid & (epr > unc)
    ] = "Accretion"

    master[f"Status_{period}"] = status

    status_columns.append(f"Status_{period}")


# =============================================================================
# 9. FULL-PERIOD 90% REGRESSION CONFIDENCE CLASSIFICATION
# =============================================================================

lrr = master["LongTerm_LRR"]

lci = master["LongTerm_LCI90"]

longterm_status = pd.Series(
    "Not assessed",
    index=master.index,
    dtype="object"
)

longterm_valid = (
    lrr.notna()
    & lci.notna()
    & (lci >= 0)
)

# DSAS LCI represents the half-width of the confidence band.
lower_bound = lrr - lci
upper_bound = lrr + lci

longterm_status.loc[longterm_valid] = (
    "Not significant at 90%"
)

longterm_status.loc[
    longterm_valid & (upper_bound < 0)
] = "Significant erosion"

longterm_status.loc[
    longterm_valid & (lower_bound > 0)
] = "Significant accretion"

master["LongTerm_LRR_90CI_Status"] = longterm_status

master["LongTerm_LRR_CI_Lower"] = lower_bound

master["LongTerm_LRR_CI_Upper"] = upper_bound

# WLR alternative trend check
wlr = master["LongTerm_WLR"]

wci = master["LongTerm_WCI90"]

wlr_valid = (
    wlr.notna()
    & wci.notna()
    & (wci >= 0)
)

master["LongTerm_WLR_90CI_Status"] = "Not assessed"

master.loc[
    wlr_valid,
    "LongTerm_WLR_90CI_Status"
] = "Not significant at 90%"

master.loc[
    wlr_valid & ((wlr + wci) < 0),
    "LongTerm_WLR_90CI_Status"
] = "Significant erosion"

master.loc[
    wlr_valid & ((wlr - wci) > 0),
    "LongTerm_WLR_90CI_Status"
] = "Significant accretion"


# =============================================================================
# 10. TRANSECT-LEVEL MOBILITY AND RESPONSE METRICS
# =============================================================================

def calculate_transect_metrics(row):

    statuses = [
        row[f"Status_{p}"]
        for p in periods
    ]

    displacements = [
        row[f"Disp_{p}"]
        for p in periods
    ]

    valid_indices = [
        i for i, s in enumerate(statuses)
        if s in [
            "Erosion",
            "Accretion",
            "Unresolved"
        ]
    ]

    erosion_indices = [
        i for i, s in enumerate(statuses)
        if s == "Erosion"
    ]

    accretion_indices = [
        i for i, s in enumerate(statuses)
        if s == "Accretion"
    ]

    unresolved_indices = [
        i for i, s in enumerate(statuses)
        if s == "Unresolved"
    ]

    valid_n = len(valid_indices)

    erosion_n = len(erosion_indices)

    accretion_n = len(accretion_indices)

    unresolved_n = len(unresolved_indices)

    directional_n = erosion_n + accretion_n

    # -----------------------------------------------------------------
    # Cumulative displacement (significant intervals only)
    # -----------------------------------------------------------------

    CED = 0.0
    CAD = 0.0

    for i in erosion_indices:

        d = displacements[i]

        if pd.notna(d):
            CED += max(0.0, -float(d))

    for i in accretion_indices:

        d = displacements[i]

        if pd.notna(d):
            CAD += max(0.0, float(d))

    # All observed interval displacement (including unresolved)
    raw_displacements = [
        float(displacements[i])
        for i in valid_indices
        if pd.notna(displacements[i])
    ]

    raw_net = (
        sum(raw_displacements)
        if raw_displacements else np.nan
    )

    raw_gross = (
        sum(abs(x) for x in raw_displacements)
        if raw_displacements else np.nan
    )

    significant_net = CAD - CED

    significant_gross = CAD + CED

    if significant_gross > 0:

        DDI = (
            (CAD - CED) /
            significant_gross
        )

        OI = (
            1 -
            abs(CAD - CED) /
            significant_gross
        )

    else:

        DDI = np.nan
        OI = np.nan

    # -----------------------------------------------------------------
    # Frequency indicators
    # -----------------------------------------------------------------

    EF = (
        erosion_n / valid_n
        if valid_n else np.nan
    )

    AF = (
        accretion_n / valid_n
        if valid_n else np.nan
    )

    persistence_share = (
        max(erosion_n, accretion_n) / directional_n
        if directional_n else np.nan
    )

    # -----------------------------------------------------------------
    # Adjacent reversal frequency
    # Do not bridge missing/unresolved intervals.
    # -----------------------------------------------------------------

    adjacent_directional_pairs = 0
    adjacent_reversals = 0

    for i in range(len(statuses) - 1):

        first = statuses[i]
        second = statuses[i + 1]

        if (
            first in ["Erosion", "Accretion"]
            and second in ["Erosion", "Accretion"]
        ):

            adjacent_directional_pairs += 1

            if first != second:
                adjacent_reversals += 1

    RFI = (
        adjacent_reversals /
        adjacent_directional_pairs
        if adjacent_directional_pairs else np.nan
    )

    # -----------------------------------------------------------------
    # Emerging change definition
    # Final two consecutive intervals must agree.
    # Earlier intervals must show at least one opposing event,
    # with no more than one earlier event in the emerging direction.
    # -----------------------------------------------------------------

    recent_two = statuses[-2:]

    earlier = statuses[:-2]

    early_erosion = earlier.count("Erosion")

    early_accretion = earlier.count("Accretion")

    emerging_erosion = (
        recent_two == ["Erosion", "Erosion"]
        and early_erosion <= 1
        and early_accretion >= 1
    )

    emerging_accretion = (
        recent_two == ["Accretion", "Accretion"]
        and early_accretion <= 1
        and early_erosion >= 1
    )

    # -----------------------------------------------------------------
    # Long-term trend discordance
    # -----------------------------------------------------------------

    if DDI < -DOMINANCE_THRESHOLD:
        interval_dominance = "Erosion-dominant"

    elif DDI > DOMINANCE_THRESHOLD:
        interval_dominance = "Accretion-dominant"

    elif pd.notna(DDI):
        interval_dominance = "Balanced"

    else:
        interval_dominance = "Unresolved"

    lt_status = row["LongTerm_LRR_90CI_Status"]

    if (
        lt_status == "Significant erosion"
        and interval_dominance == "Erosion-dominant"
    ):
        discordance = "Concordant"

    elif (
        lt_status == "Significant accretion"
        and interval_dominance == "Accretion-dominant"
    ):
        discordance = "Concordant"

    elif (
        lt_status == "Significant erosion"
        and interval_dominance == "Accretion-dominant"
    ):
        discordance = "Discordant"

    elif (
        lt_status == "Significant accretion"
        and interval_dominance == "Erosion-dominant"
    ):
        discordance = "Discordant"

    elif (
        lt_status in [
            "Significant erosion",
            "Significant accretion"
        ]
        and interval_dominance == "Balanced"
    ):
        discordance = "Mixed interval behaviour"

    else:
        discordance = "Unresolved"

    # -----------------------------------------------------------------
    # Derived metrics
    # -----------------------------------------------------------------

    return pd.Series({

        "Valid_Intervals": valid_n,

        "Directional_Intervals": directional_n,

        "Erosion_Intervals": erosion_n,

        "Accretion_Intervals": accretion_n,

        "Unresolved_Intervals": unresolved_n,

        "Erosion_Frequency": EF,

        "Accretion_Frequency": AF,

        "Erosion_Dominance_Share": (
            erosion_n / directional_n
            if directional_n else np.nan
        ),

        "Accretion_Dominance_Share": (
            accretion_n / directional_n
            if directional_n else np.nan
        ),

        "Maximum_Directional_Persistence": persistence_share,

        "Cumulative_Erosion_Displacement_m": CED,

        "Cumulative_Accretion_Displacement_m": CAD,

        "Net_Significant_Displacement_m": significant_net,

        "Gross_Significant_Mobility_m": significant_gross,

        "Net_Displacement_All_Intervals_m": raw_net,

        "Gross_Displacement_All_Intervals_m": raw_gross,

        "Directional_Dominance_Index": DDI,

        "Oscillation_Index": OI,

        "Adjacent_Directional_Comparisons": adjacent_directional_pairs,

        "Adjacent_Reversals": adjacent_reversals,

        "Reversal_Frequency_Index": RFI,

        "Interval_Dominance": interval_dominance,

        "LongTerm_Trend_Discordance": discordance,

        "Emerging_Erosion_Candidate": emerging_erosion,

        "Emerging_Accretion_Candidate": emerging_accretion

    })


metrics = master.apply(
    calculate_transect_metrics,
    axis=1
)

master = pd.concat(
    [master, metrics],
    axis=1
)


# =============================================================================
# 11. OPERATIONAL RESPONSE-REGIME CLASSIFICATION
# =============================================================================

def assign_regime(row, threshold=0.70):

    valid_n = int(row["Valid_Intervals"])

    E = int(row["Erosion_Intervals"])

    A = int(row["Accretion_Intervals"])

    directional_n = E + A

    if valid_n < MIN_VALID_INTERVALS:
        return "Insufficient temporal coverage"

    if directional_n < MIN_DIRECTIONAL_INTERVALS:
        return "Low-signal / uncertainty-dominated"

    required = math.ceil(
        threshold * directional_n
    )

    # Persistent erosion
    if (
        E >= required
        and E > A
        and A <= 1
    ):
        return "Persistent retreat"

    # Persistent accretion
    if (
        A >= required
        and A > E
        and E <= 1
    ):
        return "Persistent progradation"

    CED = row["Cumulative_Erosion_Displacement_m"]

    CAD = row["Cumulative_Accretion_Displacement_m"]

    total = CED + CAD

    if total > 0:

        ddi = (
            (CAD - CED) /
            total
        )

    else:

        ddi = np.nan

    # Oscillatory regimes
    if (
        E >= MIN_EVENTS_EACH_DIRECTION
        and A >= MIN_EVENTS_EACH_DIRECTION
    ):

        if ddi <= -DOMINANCE_THRESHOLD:
            return "Erosion-dominant oscillation"

        elif ddi >= DOMINANCE_THRESHOLD:
            return "Accretion-dominant oscillation"

        else:
            return "Balanced oscillation"

    # Emerging regimes
    if row["Emerging_Erosion_Candidate"]:
        return "Emerging retreat"

    if row["Emerging_Accretion_Candidate"]:
        return "Emerging progradation"

    # Intermittent regimes
    if E >= 2 and E > A:
        return "Intermittent retreat"

    if A >= 2 and A > E:
        return "Intermittent progradation"

    return "Low-signal / uncertainty-dominated"


REGIME_ORDER = [

    "Persistent retreat",

    "Persistent progradation",

    "Erosion-dominant oscillation",

    "Accretion-dominant oscillation",

    "Balanced oscillation",

    "Emerging retreat",

    "Emerging progradation",

    "Intermittent retreat",

    "Intermittent progradation",

    "Low-signal / uncertainty-dominated",

    "Insufficient temporal coverage"
]


master["Response_Regime"] = master.apply(
    assign_regime,
    axis=1,
    threshold=0.70
)


# =============================================================================
# 12. THRESHOLD SENSITIVITY ANALYSIS
# =============================================================================

sensitivity_parts = []

for threshold in PERSISTENCE_THRESHOLDS:

    regimes = master.apply(
        assign_regime,
        axis=1,
        threshold=threshold
    )

    counts = regimes.value_counts()

    denominator = len(master)

    for category in REGIME_ORDER:

        count = int(
            counts.get(category, 0)
        )

        sensitivity_parts.append({

            "Persistence_Threshold": threshold,

            "Regime": category,

            "Transect_Count": count,

            "Percentage": (
                100 * count / denominator
                if denominator else np.nan
            )

        })

sensitivity_table = pd.DataFrame(
    sensitivity_parts
)

master["Regime_60pct"] = master.apply(
    assign_regime,
    axis=1,
    threshold=0.60
)

master["Regime_80pct"] = master.apply(
    assign_regime,
    axis=1,
    threshold=0.80
)

master["Regime_Classification_Stable"] = (
    master["Regime_60pct"] ==
    master["Regime_80pct"]
)


# =============================================================================
# 13. INTERVAL-WISE STATISTICAL SUMMARY
# =============================================================================

interval_summaries = []

for period in periods:

    epr = master[f"EPR_{period}"]

    unc = master[f"EPRunc_{period}"]

    disp = master[f"Disp_{period}"]

    status = master[f"Status_{period}"]

    valid = (
        epr.notna()
        & unc.notna()
    )

    n = int(valid.sum())

    e_count = int(
        (status == "Erosion").sum()
    )

    a_count = int(
        (status == "Accretion").sum()
    )

    u_count = int(
        (status == "Unresolved").sum()
    )

    interval_summaries.append({

        "Interval": period.replace("_", "–"),

        "Start_Year": int(period.split("_")[0]),

        "End_Year": int(period.split("_")[1]),

        "Valid_Transects": n,

        "Missing_Transects": int((~valid).sum()),

        "Significant_Erosion_n": e_count,

        "Significant_Accretion_n": a_count,

        "Unresolved_n": u_count,

        "Erosion_Percentage": (
            100 * e_count / n if n else np.nan
        ),

        "Accretion_Percentage": (
            100 * a_count / n if n else np.nan
        ),

        "Unresolved_Percentage": (
            100 * u_count / n if n else np.nan
        ),

        "Mean_EPR_m_yr": epr[valid].mean(),

        "Median_EPR_m_yr": epr[valid].median(),

        "SD_EPR_m_yr": epr[valid].std(),

        "P25_EPR_m_yr": epr[valid].quantile(0.25),

        "P75_EPR_m_yr": epr[valid].quantile(0.75),

        "Median_EPRunc_m_yr": unc[valid].median(),

        "Median_Displacement_m": disp[valid].median(),

        "Total_Erosion_Displacement_m": (
            -disp[status == "Erosion"].clip(upper=0).sum()
        ),

        "Total_Accretion_Displacement_m": (
            disp[status == "Accretion"].clip(lower=0).sum()
        )

    })

interval_summary = pd.DataFrame(
    interval_summaries
)


# =============================================================================
# 14. ADJACENT INTERVAL TRANSITION TABLE
# =============================================================================

TRANSITION_ORDER = [
    "Erosion",
    "Unresolved",
    "Accretion"
]

transition_records = []

for i in range(len(periods) - 1):

    p1 = periods[i]
    p2 = periods[i + 1]

    first = master[f"Status_{p1}"]
    second = master[f"Status_{p2}"]

    for source in TRANSITION_ORDER:

        denominator = int(
            (first == source).sum()
        )

        for destination in TRANSITION_ORDER:

            count = int(
                (
                    (first == source)
                    & (second == destination)
                ).sum()
            )

            transition_records.append({

                "From_Interval": p1.replace("_", "–"),

                "To_Interval": p2.replace("_", "–"),

                "From_Status": source,

                "To_Status": destination,

                "Transect_Count": count,

                "Row_Percentage": (
                    100 * count / denominator
                    if denominator else np.nan
                )

            })

transition_table = pd.DataFrame(
    transition_records
)


# =============================================================================
# 15. INTEGRATED RESPONSE-REGIME TABLE
# =============================================================================

summary_records = []

for category in REGIME_ORDER:

    group = master[
        master["Response_Regime"] == category
    ].copy()

    if group.empty:
        continue

    n = len(group)

    resolved_long = group[
        group["LongTerm_LRR_90CI_Status"].isin([
            "Significant erosion",
            "Significant accretion"
        ])
    ]

    discordance_n = int(
        (
            resolved_long["LongTerm_Trend_Discordance"]
            == "Discordant"
        ).sum()
    )

    summary_records.append({

        "Response_Regime": category,

        "Transects_n": n,

        "Share_Percent": (
            100 * n / len(master)
        ),

        "Median_Erosion_Frequency": (
            group["Erosion_Frequency"].median()
        ),

        "Median_Accretion_Frequency": (
            group["Accretion_Frequency"].median()
        ),

        "Median_CED_m": (
            group["Cumulative_Erosion_Displacement_m"].median()
        ),

        "Median_CAD_m": (
            group["Cumulative_Accretion_Displacement_m"].median()
        ),

        "Median_Net_Significant_Displacement_m": (
            group["Net_Significant_Displacement_m"].median()
        ),

        "Median_Gross_Mobility_m": (
            group["Gross_Significant_Mobility_m"].median()
        ),

        "Median_Oscillation_Index": (
            group["Oscillation_Index"].median()
        ),

        "Median_Directional_Dominance_Index": (
            group["Directional_Dominance_Index"].median()
        ),

        "Median_Reversal_Frequency": (
            group["Reversal_Frequency_Index"].median()
        ),

        "Median_LongTerm_LRR_m_yr": (
            group["LongTerm_LRR"].median()
        ),

        "LongTerm_90CI_Erosion_Percent": (
            100 * (
                group["LongTerm_LRR_90CI_Status"]
                == "Significant erosion"
            ).sum() / n
        ),

        "LongTerm_90CI_Accretion_Percent": (
            100 * (
                group["LongTerm_LRR_90CI_Status"]
                == "Significant accretion"
            ).sum() / n
        ),

        "Trend_Discordance_Percent": (
            100 * discordance_n / len(resolved_long)
            if len(resolved_long) else np.nan
        ),

        "Regime_Stable_Across_Thresholds_Percent": (
            100 * group["Regime_Classification_Stable"].mean()
        )

    })

integrated_summary = pd.DataFrame(
    summary_records
)


# =============================================================================
# 16. LONG-TERM TREND DISCORDANCE SUMMARY
# =============================================================================

discordance_table = (
    master.groupby(
        [
            "LongTerm_LRR_90CI_Status",
            "Interval_Dominance",
            "LongTerm_Trend_Discordance"
        ],
        dropna=False
    )
    .size()
    .reset_index(name="Transect_Count")
)

discordance_table["Percentage_of_All_Transects"] = (
    100 *
    discordance_table["Transect_Count"] /
    max(1, len(master))
)


# =============================================================================
# 17. GEOMETRY CONSISTENCY AUDIT
# =============================================================================

def longest_line(geometry):

    if geometry is None or geometry.is_empty:
        return None

    if geometry.geom_type == "LineString":
        return geometry

    if geometry.geom_type == "MultiLineString":

        return max(
            geometry.geoms,
            key=lambda x: x.length
        )

    return None


def read_geometry_table(path):

    gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError(
            f"Missing CRS in {path}"
        )

    id_col = find_id_column(gdf)

    if id_col is None:
        raise ValueError(
            f"Transect ID not found in {path}"
        )

    gdf = gdf.to_crs(TARGET_CRS)

    gdf["Transect_Key"] = make_key(
        gdf,
        id_col
    )

    midpoints = []

    for geom in gdf.geometry:

        line = longest_line(geom)

        if line is None:
            midpoints.append(None)
        else:
            midpoints.append(
                line.interpolate(0.5, normalized=True)
            )

    gdf["Midpoint"] = midpoints

    gdf = gdf.dropna(
        subset=["Midpoint"]
    )

    return gdf[
        ["Transect_Key", "Midpoint"]
    ].copy()


geometry_paths = {}

for start, end in INTERVALS:

    path = locate_transect_shapefile(
        start,
        end
    )

    if path is not None:
        geometry_paths[f"{start}_{end}"] = path

full_geometry_path = locate_transect_shapefile(
    1990,
    2025
)

geometry_audit_records = []

geometry_tables = {}

for period, path in geometry_paths.items():

    try:

        geometry_tables[period] = read_geometry_table(path)

    except Exception as error:

        geometry_audit_records.append({

            "Dataset": period,

            "Geometry_File": str(path),

            "Status": "GEOMETRY_READ_FAILED",

            "Error": str(error)

        })


anchor_table = None
anchor_name = None

if full_geometry_path is not None:

    try:

        anchor_table = read_geometry_table(
            full_geometry_path
        )

        anchor_name = "1990_2025"

    except Exception:

        anchor_table = None


if anchor_table is None and geometry_tables:

    anchor_name = max(
        geometry_tables,
        key=lambda x: len(geometry_tables[x])
    )

    anchor_table = geometry_tables[anchor_name]


if anchor_table is not None:

    anchor_table = anchor_table.rename(
        columns={
            "Midpoint": "Reference_Midpoint"
        }
    )

    for period in periods:

        if period not in geometry_tables:

            geometry_audit_records.append({

                "Dataset": period,

                "Reference_Dataset": anchor_name,

                "Status": "GEOMETRY_UNAVAILABLE"

            })

            continue

        current = geometry_tables[period].rename(
            columns={
                "Midpoint": "Period_Midpoint"
            }
        )

        joined = anchor_table.merge(
            current,
            on="Transect_Key",
            how="inner",
            validate="one_to_one"
        )

        if len(joined):

            distances = np.array([

                a.distance(b)

                for a, b in zip(
                    joined["Reference_Midpoint"],
                    joined["Period_Midpoint"]
                )

            ])

            overlap = (
                len(joined) /
                max(1, len(anchor_table))
            )

            p95 = float(
                np.percentile(distances, 95)
            )

            median_dist = float(
                np.median(distances)
            )

            max_dist = float(
                np.max(distances)
            )

            passed = (
                overlap >= MIN_GEOMETRY_OVERLAP
                and p95 <= GEOMETRY_P95_TOLERANCE_M
            )

            geometry_audit_records.append({

                "Dataset": period,

                "Reference_Dataset": anchor_name,

                "Reference_Transects": len(anchor_table),

                "Matched_Transects": len(joined),

                "Geometry_Overlap_Percent": 100 * overlap,

                "Median_Midpoint_Difference_m": median_dist,

                "P95_Midpoint_Difference_m": p95,

                "Maximum_Midpoint_Difference_m": max_dist,

                "Status": "PASS" if passed else "REVIEW"

            })


geometry_audit = pd.DataFrame(
    geometry_audit_records
)


# =============================================================================
# 18. INPUT AND UNCERTAINTY QUALITY AUDIT
# =============================================================================

input_audit_table = pd.DataFrame(
    input_audit
)

input_audit_table["Theoretical_EPRunc_Difference"] = (
    input_audit_table["Median_EPRunc"] -
    THEORETICAL_EPRUNC
)

input_audit_table["EPRunc_Consistency_Status"] = np.where(

    input_audit_table["Median_EPRunc"].notna()
    & (
        input_audit_table["Theoretical_EPRunc_Difference"].abs()
        <= 0.20 * THEORETICAL_EPRUNC
    ),

    "Consistent with 10 m shoreline uncertainty",

    "Review DSAS uncertainty inputs"

)


# =============================================================================
# 19. FINAL QUALITY FLAGS
# =============================================================================

quality_flags = []

quality_flags.append({

    "Check": "Interval file completeness",

    "Result": (
        "PASS"
        if len(input_audit_table) == 7
        else "FAIL"
    ),

    "Details": (
        f"{len(input_audit_table)} of 7 intervals loaded"
    )

})

quality_flags.append({

    "Check": "EPRunc field availability",

    "Result": (
        "PASS"
        if input_audit_table["Median_EPRunc"].notna().all()
        else "REVIEW"
    ),

    "Details": "DSAS-generated rate uncertainty"

})

quality_flags.append({

    "Check": "EPRunc consistency against 10 m input",

    "Result": (
        "REVIEW"
        if (
            input_audit_table["EPRunc_Consistency_Status"]
            == "Review DSAS uncertainty inputs"
        ).any()
        else "PASS"
    ),

    "Details": (
        "Theoretical reference: "
        f"{THEORETICAL_EPRUNC:.4f} m/yr"
    )

})

quality_flags.append({

    "Check": "Full-period 90% LCI availability",

    "Result": (
        "PASS"
        if full_lrr_col is not None and full_lci_col is not None
        else "NOT AVAILABLE"
    ),

    "Details": (
        f"LRR={full_lrr_col}; LCI={full_lci_col}"
    )

})

if not geometry_audit.empty:

    geometry_pass = (
        geometry_audit["Status"] == "PASS"
    ).all()

else:

    geometry_pass = False

quality_flags.append({

    "Check": "Cross-period geometry consistency",

    "Result": (
        "PASS" if geometry_pass else "REVIEW"
    ),

    "Details": (
        "See geometry audit table for individual intervals."
    )

})

quality_flags.append({

    "Check": "All-seven-interval coverage",

    "Result": "REPORTED",

    "Details": (
        f"{int((master['Valid_Intervals'] == 7).sum())} "
        "transects have seven valid intervals."
    )

})

quality_table = pd.DataFrame(
    quality_flags
)


# =============================================================================
# 20. CREATE DATA DICTIONARY AND METHODOLOGICAL NOTES
# =============================================================================

data_dictionary = pd.DataFrame([

    {
        "Indicator": "Erosion Frequency",
        "Definition": "Significant erosion intervals / valid intervals",
        "Unit": "Proportion"
    },

    {
        "Indicator": "Accretion Frequency",
        "Definition": "Significant accretion intervals / valid intervals",
        "Unit": "Proportion"
    },

    {
        "Indicator": "CED",
        "Definition": "Sum of absolute displacement in significant erosion intervals",
        "Unit": "m"
    },

    {
        "Indicator": "CAD",
        "Definition": "Sum of positive displacement in significant accretion intervals",
        "Unit": "m"
    },

    {
        "Indicator": "Net Significant Displacement",
        "Definition": "CAD minus CED",
        "Unit": "m"
    },

    {
        "Indicator": "Gross Significant Mobility",
        "Definition": "CAD plus CED",
        "Unit": "m"
    },

    {
        "Indicator": "DDI",
        "Definition": "(CAD - CED) / (CAD + CED)",
        "Unit": "Dimensionless"
    },

    {
        "Indicator": "OI",
        "Definition": "1 - abs(CAD - CED) / (CAD + CED)",
        "Unit": "Dimensionless"
    },

    {
        "Indicator": "RFI",
        "Definition": "Adjacent directional reversals / adjacent directional comparisons",
        "Unit": "Proportion"
    },

    {
        "Indicator": "Long-term trend discordance",
        "Definition": "Opposing direction between interval-based dominance and significant full-period LRR",
        "Unit": "Categorical"
    }

])

method_notes = f"""
ADVANCED DSAS MULTI-INTERVAL ANALYSIS
============================================================

Study period: 1990–2025
Intervals: 7 consecutive five-year intervals

Input positional uncertainty: {SHORELINE_UNCERTAINTY_M} m
Regression confidence interval: {CONFIDENCE_LEVEL}%

Theoretical five-year EPRunc:
sqrt(10^2 + 10^2) / 5 = {THEORETICAL_EPRUNC:.6f} m/year

Significant erosion:
EPR < -EPRunc

Significant accretion:
EPR > +EPRunc

Unresolved:
-EPRunc <= EPR <= +EPRunc

EPRunc is used as the DSAS-generated rate uncertainty.
It is not multiplied by the 90% confidence level.

The full-period 90% LCI is treated as a confidence
interval half-width around LRR, where available.

Lower CI = LRR - LCI90
Upper CI = LRR + LCI90

Significant long-term erosion:
Upper CI < 0

Significant long-term accretion:
Lower CI > 0

Cumulative displacements:
EPR multiplied by the five-year interval duration.

CED and CAD include only uncertainty-screened directional
intervals. Net and gross all-interval displacement are
also retained separately.

Directional transitions are counted only between adjacent
intervals when both observations are directionally resolved.
Missing or unresolved intervals are not bridged.

Regime classes are operational analytical categories,
not pre-existing DSAS outputs.

Threshold sensitivity:
{PERSISTENCE_THRESHOLDS}

Emerging retreat/progradation:
The final two consecutive intervals must show the same
significant direction, with no more than one earlier
event in that direction and at least one earlier opposing event.

Geometry consistency:
Transect midpoints are compared in {TARGET_CRS}.
P95 displacement tolerance = {GEOMETRY_P95_TOLERANCE_M} m.

Important limitations:
1. Directional classifications depend on correct baseline orientation.
2. Net cumulative displacement requires spatially comparable transects.
3. Confidence intervals do not prove physical causation.
4. The operational response regimes require sensitivity and
   independent geomorphic interpretation.
5. No causal sediment or hydrodynamic attribution is performed.

Generated: {datetime.now().isoformat()}
"""

# =============================================================================
# 21. EXPORT ALL TABLES
# =============================================================================

master_path = (
    TABLE_DIR /
    "01_Transectwise_Integrated_Response_Database.csv"
)

summary_path = (
    TABLE_DIR /
    "02_Integrated_Response_Regime_Summary.csv"
)

interval_path = (
    TABLE_DIR /
    "03_Interval_Wise_Statistics.csv"
)

transition_path = (
    TABLE_DIR /
    "04_Adjacent_Interval_Transition_Statistics.csv"
)

sensitivity_path = (
    TABLE_DIR /
    "05_Persistence_Threshold_Sensitivity.csv"
)

discordance_path = (
    TABLE_DIR /
    "06_LongTerm_Trend_Discordance.csv"
)

geometry_path = (
    AUDIT_DIR /
    "07_Geometry_Consistency_Audit.csv"
)

input_path = (
    AUDIT_DIR /
    "08_DSAS_Input_and_Uncertainty_Audit.csv"
)

quality_path = (
    AUDIT_DIR /
    "09_Quality_Control_Flags.csv"
)

dictionary_path = (
    REPORT_DIR /
    "10_Indicator_Data_Dictionary.csv"
)

master.to_csv(
    master_path,
    index=False
)

integrated_summary.to_csv(
    summary_path,
    index=False
)

interval_summary.to_csv(
    interval_path,
    index=False
)

transition_table.to_csv(
    transition_path,
    index=False
)

sensitivity_table.to_csv(
    sensitivity_path,
    index=False
)

discordance_table.to_csv(
    discordance_path,
    index=False
)

geometry_audit.to_csv(
    geometry_path,
    index=False
)

input_audit_table.to_csv(
    input_path,
    index=False
)

quality_table.to_csv(
    quality_path,
    index=False
)

data_dictionary.to_csv(
    dictionary_path,
    index=False
)

with open(
    REPORT_DIR / "11_Analysis_Methodology.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(method_notes)


# =============================================================================
# 22. CREATE FORMATTED EXCEL WORKBOOK
# =============================================================================

excel_path = (
    TABLE_DIR /
    "DSAS_Advanced_Response_Regime_Final_Tables.xlsx"
)

sheets = {

    "Integrated_Regime": integrated_summary,

    "Transect_Database": master,

    "Interval_Statistics": interval_summary,

    "Transitions": transition_table,

    "Threshold_Sensitivity": sensitivity_table,

    "Trend_Discordance": discordance_table,

    "Geometry_Audit": geometry_audit,

    "Input_Audit": input_audit_table,

    "Quality_Flags": quality_table,

    "Data_Dictionary": data_dictionary

}

with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    for sheet_name, dataframe in sheets.items():

        dataframe.to_excel(
            writer,
            sheet_name=sheet_name[:31],
            index=False
        )

    workbook = writer.book

    for worksheet in workbook.worksheets:

        worksheet.freeze_panes = "A2"

        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )

        for cell in worksheet[1]:

            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )

            cell.fill = PatternFill(
                "solid",
                fgColor="17365D"
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True
            )

        worksheet.row_dimensions[1].height = 32

        for column in worksheet.columns:

            letter = get_column_letter(
                column[0].column
            )

            max_length = max(

                len(str(cell.value))
                if cell.value is not None
                else 0

                for cell in column
            )

            worksheet.column_dimensions[letter].width = min(
                max(max_length + 2, 12),
                42
            )

        worksheet.sheet_view.showGridLines = False


# =============================================================================
# 23. PRINT SUMMARY TABLES
# =============================================================================

pd.set_option(
    "display.max_columns",
    30
)

pd.set_option(
    "display.width",
    220
)

pd.set_option(
    "display.max_colwidth",
    35
)

print("\n" + "=" * 78)
print("TABLE 1 — INTEGRATED RESPONSE-REGIME SUMMARY")
print("=" * 78)

display(
    integrated_summary.round(3)
)

print("\n" + "=" * 78)
print("TABLE 2 — INTERVAL-WISE STATISTICS")
print("=" * 78)

display(
    interval_summary.round(3)
)

print("\n" + "=" * 78)
print("TABLE 3 — PERSISTENCE THRESHOLD SENSITIVITY")
print("=" * 78)

display(
    sensitivity_table.round(3)
)

print("\n" + "=" * 78)
print("TABLE 4 — LONG-TERM TREND DISCORDANCE")
print("=" * 78)

display(
    discordance_table.round(3)
)

print("\n" + "=" * 78)
print("TABLE 5 — GEOMETRY CONSISTENCY AUDIT")
print("=" * 78)

display(geometry_audit)

print("\n" + "=" * 78)
print("TABLE 6 — DSAS INPUT AND UNCERTAINTY AUDIT")
print("=" * 78)

display(
    input_audit_table.round(4)
)

print("\n" + "=" * 78)
print("TABLE 7 — QUALITY CONTROL")
print("=" * 78)

display(quality_table)

print("\n" + "=" * 78)
print("ADJACENT INTERVAL TRANSITION STATISTICS")
print("=" * 78)

display(
    transition_table.round(3)
)

print("\n" + "=" * 78)
print("TRANSECT-LEVEL MASTER DATA — FIRST 20 ROWS")
print("=" * 78)

display(
    master.head(20).round(3)
)


# =============================================================================
# 24. FINAL EXECUTION REPORT
# =============================================================================

print("\n" + "=" * 78)
print("ANALYSIS COMPLETED — TABLES ONLY")
print("=" * 78)

print("Unique transects:", len(master))

print(
    "Transects with all 7 valid intervals:",
    int((master["Valid_Intervals"] == 7).sum())
)

print(
    "Transects with at least 5 valid intervals:",
    int((master["Valid_Intervals"] >= 5).sum())
)

print(
    "Transects with 90% LRR confidence information:",
    int(
        master["LongTerm_LRR_90CI_Status"]
        .ne("Not assessed").sum()
    )
)

print(
    "Median 90% long-term LRR CI:",
    master["LongTerm_LCI90"].median()
)

print(
    "Median EPRunc across intervals:",
    master[
        [f"EPRunc_{p}" for p in periods]
    ].median().median()
)

print("\nMain output folders:")

print("Tables:", TABLE_DIR)
print("QA:", AUDIT_DIR)
print("Methodology:", REPORT_DIR)

print("\nExcel workbook:")
print(excel_path)

print("\nNo figures were generated.")

print("=" * 78)
