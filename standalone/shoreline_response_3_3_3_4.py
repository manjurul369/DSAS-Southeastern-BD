"""Reproduce the multi-interval shoreline response (Section 3.3) and
alongshore continuity (Section 3.4) analyses from the executed research notebook.

Single-file, command-line version of Part A steps a1, a3 and a5 of this repository
(src/regimes/). It produces the same tables; the repository pipeline (run_all.py)
additionally draws Figs. 4 and 6 and assembles the manuscript tables.

Required packages: numpy, pandas, geopandas, shapely, matplotlib, openpyxl.

Run on the data of this repository (from the repository root):
    python standalone/shoreline_response_3_3_3_4.py \\
        --interval-root data/dsas \\
        --output-root results/standalone

General use:
    python shoreline_response_3_3_3_4.py \\
        --interval-root /path/to/DSAS_Raw_extracted \\
        --alongshore-root /path/to/DSAS_Raw_recovered \\
        --output-root /path/to/output

The interval root must contain the seven five-year DSAS rates CSV files and the
1990-2025 full-period rates CSV. It may also contain the period Transects.shp
files used by the geometry-consistency audit. Rate filenames must identify the
period and contain the word 'rates'; several copies of the same rates file are
accepted only if they are byte-identical. The alongshore root must contain
1990-2025/Transects.shp with pk_uid, transorder and tcd fields.

Execution order: (1) integrated transect-level response analysis; (2) the 4x4
Erosion/Unresolved/Accretion/Missing temporal-transition fingerprint and
complete-case regime-signature figure; (3) alongshore run-length and adjacency
analysis. The fixed expected master population is 1,464 transects, as in the
executed analysis.
"""

import argparse
import math
import re
import textwrap
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run the manuscript's Sections 3.3 and 3.4 analyses from DSAS CSV "
            "and transect geometry inputs."
        )
    )
    parser.add_argument(
        "--interval-root",
        type=Path,
        required=True,
        help="Folder containing the interval and full-period DSAS rates CSVs."
    )
    parser.add_argument(
        "--alongshore-root",
        type=Path,
        default=None,
        help=(
            "Folder containing 1990-2025/Transects.shp. Defaults to "
            "--interval-root when omitted."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("shoreline_response_outputs"),
        help="Destination folder for all tables, audits, figures and reports."
    )
    return parser.parse_args()


ARGS = parse_arguments()
INPUT_ROOT = ARGS.interval_root.expanduser().resolve()
RAW = (
    ARGS.alongshore_root.expanduser().resolve()
    if ARGS.alongshore_root is not None
    else INPUT_ROOT
)
OUTPUT_BASE = ARGS.output_root.expanduser().resolve()

if not INPUT_ROOT.is_dir():
    raise FileNotFoundError(f"Interval input folder not found: {INPUT_ROOT}")
if not RAW.is_dir():
    raise FileNotFoundError(f"Alongshore geometry folder not found: {RAW}")

OUTPUT_ROOT = OUTPUT_BASE / "DSAS_Advanced_Response_Regime_Analysis"
TABLE_DIR = OUTPUT_ROOT / "01_Tables"
AUDIT_DIR = OUTPUT_ROOT / "02_Quality_Assurance"
REPORT_DIR = OUTPUT_ROOT / "03_Methodology"
for folder in (TABLE_DIR, AUDIT_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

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
MIN_EVENTS_EACH_DIRECTION = 2
DOMINANCE_THRESHOLD = 0.20
GEOMETRY_P95_TOLERANCE_M = 5.0
MIN_GEOMETRY_OVERLAP = 0.95
TARGET_CRS = "EPSG:32646"
THEORETICAL_EPRUNC = math.sqrt(10.0**2 + 10.0**2) / INTERVAL_YEARS

print("INPUT ROOT:", INPUT_ROOT)
print("ALONGSHORE ROOT:", RAW)
print("OUTPUT ROOT:", OUTPUT_BASE)
print("Expected five-year EPRunc:", round(THEORETICAL_EPRUNC, 4), "m/yr")


def display(dataframe):
    print(dataframe.to_string(index=False))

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
            f"Cannot locate {file_type} CSV for {period} under {INPUT_ROOT}."
        )

    candidates = sorted(set(candidates))

    # Identical copies of one file (e.g. the DSAS_TEMP output and its copy
    # in CSV/) are not ambiguous: keep one of them.
    if len({path.read_bytes() for path in candidates}) == 1:
        candidates = candidates[:1]

    if len(candidates) > 1:
        candidate_list = "\n".join(str(path) for path in candidates)
        raise RuntimeError(
            f"Ambiguous {file_type} CSV selection for {period}. "
            "More than one file matches; remove/relocate duplicates so that "
            "exactly one intended DSAS rates CSV remains. Candidates:\n"
            f"{candidate_list}"
        )

    return candidates[0]


def locate_transect_shapefile(start, end):

    period = f"{start}-{end}"

    candidates = [
        p for p in INPUT_ROOT.rglob("Transects.shp")
        if period in str(p).replace("_", "-")
    ]

    candidates = sorted(set(candidates))

    if not candidates:
        return None

    if len(candidates) > 1:
        candidate_list = "\n".join(str(path) for path in candidates)
        raise RuntimeError(
            f"Ambiguous Transects.shp selection for {period}. "
            f"Found multiple files:\n{candidate_list}"
        )

    return candidates[0]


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

    frame["Source_File"] = str(csv_path)

    if frame["Transect_Key"].duplicated().any():
        raise ValueError(
            f"Duplicate keys found in interval {period}"
        )

    if (frame["EPRunc"].dropna() < 0).any():
        raise ValueError(
            f"Negative EPRunc found in {period}"
        )

                                                          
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

        "Source_File": str(csv_path),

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

                        
    if (
        E >= required
        and E > A
        and A <= 1
    ):
        return "Persistent retreat"

                          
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

                         
    if (
        E >= MIN_EVENTS_EACH_DIRECTION
        and A >= MIN_EVENTS_EACH_DIRECTION
    ):

        if ddi <= -DOMINANCE_THRESHOLD:  # DDI <= -0.20 (Section 3.3)
            return "Erosion-dominant oscillation"

        elif ddi >= DOMINANCE_THRESHOLD:  # DDI >= 0.20 (Section 3.3)
            return "Accretion-dominant oscillation"

        else:
            return "Balanced oscillation"

                      
    if row["Emerging_Erosion_Candidate"]:
        return "Emerging retreat"

    if row["Emerging_Accretion_Candidate"]:
        return "Emerging progradation"

                          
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


MASTER_FILE = TABLE_DIR / "01_Transectwise_Integrated_Response_Database.csv"
ROOT = OUTPUT_ROOT
OUTPUT_DIR = ROOT / "04_Figures"
QA_DIR = AUDIT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MASTER_FILE.exists():
    raise FileNotFoundError(f"Master database unavailable: {MASTER_FILE}")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "text.color": "#1F2A30",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PERIODS = ["1990_1995", "1995_2000", "2000_2005", "2005_2010",
           "2010_2015", "2015_2020", "2020_2025"]
PERIOD_LABELS = [p.replace("_", "–") for p in PERIODS]
STATES = ["Erosion", "Unresolved", "Accretion", "Missing"]
STATE_SHORT = {"Erosion": "E", "Unresolved": "U", "Accretion": "A", "Missing": "M"}
STATE_COLORS = {"Erosion": "#A52A48", "Unresolved": "#9DA8AE",
                "Accretion": "#087E79", "Missing": "#D9D3C7"}
STATE_TEXT = {"Erosion": "#8E1F3A", "Unresolved": "#56646C",
              "Accretion": "#066B66", "Missing": "#7A7366"}
REGIME_ORDER = ["Persistent retreat", "Erosion-dominant oscillation",
                "Accretion-dominant oscillation", "Balanced oscillation",
                "Low-signal / uncertainty-dominated", "Insufficient temporal coverage"]
REGIME_NAMES = {
    "Persistent retreat": "Persistent retreat",
    "Erosion-dominant oscillation": "Erosion-led oscillation",
    "Accretion-dominant oscillation": "Accretion-led oscillation",
    "Balanced oscillation": "Balanced oscillation",
    "Low-signal / uncertainty-dominated": "Low signal",
    "Insufficient temporal coverage": "Insufficient coverage",
}
REGIME_COLORS = {
    "Persistent retreat": "#6B1535",
    "Erosion-dominant oscillation": "#D8644E",
    "Accretion-dominant oscillation": "#1F8A9E",
    "Balanced oscillation": "#8B6DB0",
    "Low-signal / uncertainty-dominated": "#8E9AA3",
    "Insufficient temporal coverage": "#CFCAC0",
}
df = pd.read_csv(MASTER_FILE)
df["Transect_Key"] = df["Transect_Key"].astype(str).str.strip()
if df["Transect_Key"].duplicated().any():
    raise ValueError("Duplicate transect IDs found.")

required = ["Response_Regime", "Erosion_Frequency", "Accretion_Frequency",
            "Cumulative_Erosion_Displacement_m", "Cumulative_Accretion_Displacement_m",
            "Net_Significant_Displacement_m", "Gross_Significant_Mobility_m",
            "Oscillation_Index", "Reversal_Frequency_Index", "LongTerm_LRR",
            "LongTerm_LRR_90CI_Status", "Regime_Classification_Stable",
            "Valid_Intervals"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required analytical variable: {col}")

for period in PERIODS:
    col = f"Status_{period}"
    if col not in df.columns:
        raise ValueError(f"Missing interval column: {col}")
    df[col] = df[col].fillna("Missing").astype(str).str.strip()
    df.loc[~df[col].isin(STATES), col] = "Missing"

unknown = set(df["Response_Regime"].dropna().unique()) - set(REGIME_ORDER)
if unknown:
    raise ValueError(f"Unrecognised response classes: {unknown}")


records = []
for i in range(len(PERIODS) - 1):
    prev = df[f"Status_{PERIODS[i]}"]
    curr = df[f"Status_{PERIODS[i + 1]}"]
    name = f"{PERIOD_LABELS[i]} → {PERIOD_LABELS[i + 1]}"
    for src in STATES:
        mask = prev == src
        denom = int(mask.sum())
        for dst in STATES:
            cnt = int((mask & (curr == dst)).sum())
            records.append({
                "Transition": name, "From": src, "To": dst,
                "N_Source": denom, "N_Transition": cnt,
                "Conditional_Percentage": 100 * cnt / denom if denom else np.nan,
            })
transition_df = pd.DataFrame(records)


complete = df[df["Valid_Intervals"] == 7].copy()
if complete.empty:
    raise ValueError("No transects have complete 7-interval coverage.")

complete["EF_pct"] = complete["Erosion_Frequency"] * 100
complete["AF_pct"] = complete["Accretion_Frequency"] * 100
complete["CED_km"] = complete["Cumulative_Erosion_Displacement_m"] / 1000
complete["CAD_km"] = complete["Cumulative_Accretion_Displacement_m"] / 1000
complete["NCD_km"] = complete["Net_Significant_Displacement_m"] / 1000
complete["GSM_km"] = complete["Gross_Significant_Mobility_m"] / 1000
complete["OI"] = complete["Oscillation_Index"]
complete["RFI"] = complete["Reversal_Frequency_Index"]
complete["LRR"] = complete["LongTerm_LRR"]

complete["LRR_Resolved"] = complete["LongTerm_LRR_90CI_Status"].isin(
    ["Significant erosion", "Significant accretion"])

if "LongTerm_Trend_Discordance" in complete.columns:
    complete["LRR_Discordant"] = (
        complete["LongTerm_Trend_Discordance"] == "Discordant").astype(float)
else:
    print("WARNING: LongTerm_Trend_Discordance not found; discordance column shows '—'.")
    complete["LRR_Discordant"] = np.nan

complete["Threshold_Stable"] = (
    complete["Regime_Classification_Stable"].astype(str).str.strip().str.lower()
    .isin(["true", "1", "yes"])).astype(float)

                                  
METRICS = [
    ("EF_pct", "Erosion\nfreq. (%)", "Frequency"),
    ("AF_pct", "Accretion\nfreq. (%)", "Frequency"),
    ("CED_km", "CED\n(km)", "Displacement"),
    ("CAD_km", "CAD\n(km)", "Displacement"),
    ("NCD_km", "Net disp.\n(km)", "Displacement"),
    ("GSM_km", "Gross mob.\n(km)", "Displacement"),
    ("OI", "Oscillation\nindex", "Dynamics"),
    ("RFI", "Reversal\nfreq. index", "Dynamics"),
    ("LRR", "LRR\n(m/year)", "Long-term"),
    ("LRR_discordance", "Discordant\nLRR (%)", "Long-term"),
    ("Threshold_Stable", "Threshold\nstable (%)", "Stability"),
]
metric_keys = [m[0] for m in METRICS]

summary = []
for regime in REGIME_ORDER:
    all_r = df[df["Response_Regime"] == regime]
    grp = complete[complete["Response_Regime"] == regime]
    rec = {"Regime": regime, "N_Total": len(all_r), "N_Complete": len(grp),
           "Share_Percent": 100 * len(all_r) / len(df)}
    for key in metric_keys:
        if len(grp) == 0:
            rec[key] = np.nan
        elif key == "LRR_discordance":
            elig = grp[grp["LRR_Resolved"]]
            rec[key] = 100 * elig["LRR_Discordant"].mean() if len(elig) else np.nan
        elif key == "Threshold_Stable":
            rec[key] = 100 * grp["Threshold_Stable"].mean()
        else:
            rec[key] = pd.to_numeric(grp[key], errors="coerce").median()
    summary.append(rec)
regime_summary = pd.DataFrame(summary)


Z = pd.DataFrame(index=regime_summary.index, columns=metric_keys, dtype=float)
for key in metric_keys:
    values = pd.to_numeric(regime_summary[key], errors="coerce")
    valid = values.dropna()
    if len(valid) < 2:
        Z[key] = np.nan
        continue
    med = valid.median()
    iqr = valid.quantile(0.75) - valid.quantile(0.25)
    if iqr > 1e-12:
        Z[key] = 0.6745 * (values - med) / iqr
    else:
        sd = valid.std(ddof=0)
        Z[key] = 0.0 if (not np.isfinite(sd) or sd < 1e-12) else (values - med) / sd
Z = Z.clip(-2.5, 2.5)


TRANSITION_CMAP = LinearSegmentedColormap.from_list(
    "TransitionDensity",
    ["#F7F4EC", "#DCE9E2", "#8CC5B7", "#2F8F94", "#134A62"], N=256)

SIGNATURE_CMAP = LinearSegmentedColormap.from_list(
    "RegimeSignature",
    ["#2A5A80", "#6FA6B5", "#F1EEE2", "#E8A878", "#A83C50"], N=256)

TR_NORM = Normalize(0, 100)
Z_LIM = 2.5


FIG_W = 11.5
MARGIN = 0.30
X_LABEL_W = 2.35                                    
X0 = MARGIN + X_LABEL_W                                  
X1 = FIG_W - MARGIN                                           
AVAIL = X1 - X0

                                                                             
T_A_TITLE = 0.32
T_A_SUB = 0.58
T_FROM = 0.98
T_FROM_LINE = 1.12
T_DEST = 1.20                                                     
DEST_H = 0.20
T_TR_ROWS = T_DEST + DEST_H + 0.10
TR_ROW_H, TR_GAP = 0.44, 0.05
TR_PITCH = TR_ROW_H + TR_GAP
T_TR_END = T_TR_ROWS + 6 * TR_PITCH - TR_GAP

T_LEG1_TITLE = T_TR_END + 0.38
T_LEG1_BAR = T_LEG1_TITLE + 0.16
LEG_BAR_H = 0.13
T_LEG1_TICKS = T_LEG1_BAR + LEG_BAR_H + 0.13

T_DIVIDER = T_LEG1_TICKS + 0.36

                                                                             
T_B_TITLE = T_DIVIDER + 0.30
T_B_SUB = T_B_TITLE + 0.26
T_CAT = T_B_SUB + 0.36
T_CAT_LINE = T_CAT + 0.12
T_HDR = T_CAT_LINE + 0.07
HDR_H = 0.44
T_SIG_ROWS = T_HDR + HDR_H + 0.09
SIG_ROW_H, SIG_GAP = 0.48, 0.05
SIG_PITCH = SIG_ROW_H + SIG_GAP
T_SIG_END = T_SIG_ROWS + 6 * SIG_PITCH - SIG_GAP

T_LEG2_TITLE = T_SIG_END + 0.38
T_LEG2_BAR = T_LEG2_TITLE + 0.16
T_LEG2_TICKS = T_LEG2_BAR + LEG_BAR_H + 0.13

T_NOTES = T_LEG2_TICKS + 0.38
FIG_H = T_NOTES + 0.85


def Y(t):
    return FIG_H - t


GROUP_GAP = 0.10
CW = (AVAIL - 3 * GROUP_GAP) / 16.0
CELL_PAD = 0.012


def tr_x(col):
    g = col // 4
    return X0 + col * CW + g * GROUP_GAP


MW = AVAIL / len(METRICS)
SIG_PAD = 0.014


fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")


def rect(x, t_top, w, h, fc, ec="none", lw=0.0, z=2):
    ax.add_patch(Rectangle((x, Y(t_top) - h), w, h, facecolor=fc,
                           edgecolor=ec, linewidth=lw, zorder=z))


def label(x, t, s, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return ax.text(x, Y(t), s, zorder=10, **kw)


def hgradient(x, t_top, w, h, cmap, n=256):
    grad = np.linspace(0, 1, n).reshape(1, -1)
    ax.imshow(grad, extent=[x, x + w, Y(t_top) - h, Y(t_top)], cmap=cmap,
              aspect="auto", zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((x, Y(t_top) - h), w, h, fill=False,
                           edgecolor="#49545A", linewidth=0.5, zorder=4))


label(MARGIN, T_A_TITLE, "a", fontsize=12, fontweight="bold", color="#173D50")
label(MARGIN + 0.22, T_A_TITLE, "Temporal transition fingerprint",
      fontsize=11, fontweight="bold", color="#173D50")
label(MARGIN + 0.22, T_A_SUB,
      "Conditional transition between the shoreline-change states of consecutive "
      "five-year intervals",
      fontsize=7.4, color="#5F6E76")

label(MARGIN, T_DEST + DEST_H / 2, "Interval pair", fontsize=7.2,
      fontweight="bold", color="#5F6E76")

for s_idx, src in enumerate(STATES):
    gx0 = tr_x(s_idx * 4)
    gx1 = tr_x(s_idx * 4 + 3) + CW
    label((gx0 + gx1) / 2, T_FROM, "FROM " + src.upper(), ha="center",
          fontsize=7.2, fontweight="bold", color=STATE_TEXT[src])
    ax.plot([gx0 + 0.03, gx1 - 0.03], [Y(T_FROM_LINE)] * 2, color=STATE_COLORS[src],
            linewidth=2.0, solid_capstyle="round", zorder=5)
    for d_idx, dst in enumerate(STATES):
        x = tr_x(s_idx * 4 + d_idx)
        rect(x + CELL_PAD, T_DEST, CW - 2 * CELL_PAD, DEST_H,
             STATE_COLORS[dst])
        label(x + CW / 2, T_DEST + DEST_H / 2, STATE_SHORT[dst], ha="center",
              fontsize=7.4, fontweight="bold",
              color="#2A2F33" if dst == "Missing" else "white")

for p in range(6):
    t_row = T_TR_ROWS + p * TR_PITCH
    name = f"{PERIOD_LABELS[p]} → {PERIOD_LABELS[p + 1]}"
    label(MARGIN, t_row + TR_ROW_H / 2, f"{PERIOD_LABELS[p]}  →  {PERIOD_LABELS[p + 1]}",
          fontsize=7.6, color="#263840")
    cur = transition_df[transition_df["Transition"] == name]
    for s_idx, src in enumerate(STATES):
        for d_idx, dst in enumerate(STATES):
            rec = cur[(cur["From"] == src) & (cur["To"] == dst)]
            pct = float(rec["Conditional_Percentage"].iloc[0]) if len(rec) else np.nan
            cnt = int(rec["N_Transition"].iloc[0]) if len(rec) else 0
            x = tr_x(s_idx * 4 + d_idx)
            if np.isfinite(pct):
                fc = TRANSITION_CMAP(TR_NORM(pct))
                tc = "white" if pct >= 45 else "#233640"
                txt = f"{pct:.1f}%\n{cnt:,}"
            else:
                fc, tc, txt = "#F3F1EA", "#6A767E", "—"
            persist = src == dst and src != "Missing"
            rect(x + CELL_PAD, t_row, CW - 2 * CELL_PAD, TR_ROW_H, fc,
                 ec="#1F2A30" if persist else "none",
                 lw=0.9 if persist else 0.0, z=6 if persist else 2)
            label(x + CW / 2, t_row + TR_ROW_H / 2, txt, ha="center", fontsize=6.2,
                  color=tc, linespacing=1.12)

                                                                             
LEG_W = 4.0
label(X0, T_LEG1_TITLE, "CONDITIONAL TRANSITION FREQUENCY", fontsize=6.8,
      fontweight="bold", color="#4C5C64")
hgradient(X0, T_LEG1_BAR, LEG_W, LEG_BAR_H, TRANSITION_CMAP)
for v in (0, 25, 50, 75, 100):
    xv = X0 + v / 100 * LEG_W
    ax.plot([xv, xv], [Y(T_LEG1_BAR) - LEG_BAR_H, Y(T_LEG1_BAR) - LEG_BAR_H - 0.03],
            color="#49545A", linewidth=0.5, zorder=5)
    label(xv, T_LEG1_TICKS, f"{v}%", ha="center", fontsize=6.4, color="#5F6E76")

NOTE_X = X0 + LEG_W + 0.55
for k, line in enumerate([
        "Cell: row-normalised % of source-state transects,",
        "second line = transect count",
        "Dark outline: persistence of the same state",
        "E erosion · U unresolved · A accretion · M missing data (not a geomorphic state)"]):
    label(NOTE_X, T_LEG1_TITLE + k * 0.19, line, fontsize=6.6, color="#5F6E76")


ax.plot([MARGIN, X1], [Y(T_DIVIDER)] * 2, color="#CBD2D5", linewidth=0.8, zorder=1)


label(MARGIN, T_B_TITLE, "b", fontsize=12, fontweight="bold", color="#173D50")
label(MARGIN + 0.22, T_B_TITLE, "Multi-dimensional response-regime signatures",
      fontsize=11, fontweight="bold", color="#173D50")
label(MARGIN + 0.22, T_B_SUB,
      "Median indicator values of transects with complete seven-interval records",
      fontsize=7.4, color="#5F6E76")

                   
cats, start = [], 0
for i, (_, _, cat) in enumerate(METRICS):
    if i == len(METRICS) - 1 or METRICS[i + 1][2] != cat:
        cats.append((cat, start, i))
        start = i + 1
for cat, i0, i1 in cats:
    cx0 = X0 + i0 * MW + 0.04
    cx1 = X0 + (i1 + 1) * MW - 0.04
    label((cx0 + cx1) / 2, T_CAT, cat.upper(), ha="center", fontsize=6.3,
          fontweight="bold", color="#6A7A83")
    ax.plot([cx0, cx1], [Y(T_CAT_LINE)] * 2, color="#9AA8AF", linewidth=0.8,
            solid_capstyle="round", zorder=5)

for i, (key, hdr, _) in enumerate(METRICS):
    x = X0 + i * MW
    rect(x + SIG_PAD, T_HDR, MW - 2 * SIG_PAD, HDR_H, "#EEF2F3")
    label(x + MW / 2, T_HDR + HDR_H / 2, hdr, ha="center", fontsize=6.7,
          fontweight="bold", color="#2F4752", linespacing=1.15)


def fmt(key, v):
    if pd.isna(v):
        return "—"
    if key in ("EF_pct", "AF_pct", "LRR_discordance", "Threshold_Stable"):
        return f"{v:.1f}".replace("-", "\u2212")
    return f"{v:.2f}".replace("-", "\u2212")


for r, regime in enumerate(REGIME_ORDER):
    t_row = T_SIG_ROWS + r * SIG_PITCH
    row = regime_summary[regime_summary["Regime"] == regime].iloc[0]
    n_total, n_complete = int(row["N_Total"]), int(row["N_Complete"])

    rect(MARGIN, t_row + 0.04, 0.09, SIG_ROW_H - 0.08, REGIME_COLORS[regime])
    label(MARGIN + 0.17, t_row + SIG_ROW_H * 0.34, REGIME_NAMES[regime],
          fontsize=7.8, fontweight="bold", color="#26363E")
    label(MARGIN + 0.17, t_row + SIG_ROW_H * 0.74,
          f"n = {n_total:,} ({row['Share_Percent']:.1f}%) · 7/7 = {n_complete:,}",
          fontsize=6.3, color="#74818A")

    if n_complete == 0:
        rect(X0 + SIG_PAD, t_row, AVAIL - 2 * SIG_PAD, SIG_ROW_H, "#F2F0EA",
             ec="#D5D1C7", lw=0.5)
        label(X0 + AVAIL / 2, t_row + SIG_ROW_H / 2,
              "Not evaluable — no transect has a complete seven-interval record",
              ha="center", fontsize=6.9, color="#7B8388", style="italic")
        continue

    for c, (key, _, _) in enumerate(METRICS):
        x = X0 + c * MW
        value, z = row[key], Z.loc[row.name, key]
        if pd.isna(value) or pd.isna(z):
            fc, tc, txt = "#F0EFEB", "#7C8385", "—"
        else:
            fc = SIGNATURE_CMAP((float(z) + Z_LIM) / (2 * Z_LIM))
            tc = "white" if abs(float(z)) > 1.45 else "#26343B"
            txt = fmt(key, float(value))
        rect(x + SIG_PAD, t_row, MW - 2 * SIG_PAD, SIG_ROW_H, fc)
        label(x + MW / 2, t_row + SIG_ROW_H / 2, txt, ha="center",
              fontsize=7.2, color=tc, fontweight="medium")

                                                                             
label(X0, T_LEG2_TITLE, "RELATIVE REGIME CONTRAST  ·  ROBUST STANDARDISED MEDIAN",
      fontsize=6.8, fontweight="bold", color="#4C5C64")
hgradient(X0, T_LEG2_BAR, LEG_W, LEG_BAR_H, SIGNATURE_CMAP)
label(X0, T_LEG2_TICKS, "Lower", ha="left", fontsize=6.4, color="#5F6E76")
label(X0 + LEG_W / 2, T_LEG2_TICKS, "Cross-regime median", ha="center",
      fontsize=6.4, color="#5F6E76")
label(X0 + LEG_W, T_LEG2_TICKS, "Higher", ha="right", fontsize=6.4, color="#5F6E76")
ax.plot([X0 + LEG_W / 2] * 2, [Y(T_LEG2_BAR) - LEG_BAR_H, Y(T_LEG2_BAR) - LEG_BAR_H - 0.03],
        color="#49545A", linewidth=0.5, zorder=5)

label(NOTE_X, T_LEG2_TITLE, "Colour = relative contrast between regimes (clipped at ±2.5);",
      fontsize=6.6, color="#5F6E76")
label(NOTE_X, T_LEG2_TITLE + 0.20, "it is not a quality score or a significance test.",
      fontsize=6.6, color="#5F6E76")


note = (
    "Transition cells are normalised by the state observed in the earlier interval of each pair. "
    "CED, cumulative erosion displacement; CAD, cumulative accretion displacement; "
    "Net disp., net significant displacement; Gross mob., gross significant mobility; "
    "LRR, long-term linear regression rate (1990–2025); Discordant LRR, share of transects "
    "with a 90% CI-resolved LRR whose sign disagrees with the interval-based regime; "
    "Threshold stable, share of transects whose regime is unchanged under threshold sensitivity tests."
)
ax.text(MARGIN, Y(T_NOTES), textwrap.fill(note, 175), fontsize=6.2, color="#6A767E",
        ha="left", va="top", linespacing=1.45, zorder=10)


fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()

boxes = []
for t in ax.texts:
    if not t.get_text().strip():
        continue
    bb = t.get_window_extent(renderer)
    (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    boxes.append((t.get_text().replace("\n", " ⏎ ")[:40], x0, y0, x1, y1))

issues = []
tol = 0.004
for k, (name, x0, y0, x1, y1) in enumerate(boxes):
    if x0 < -tol or y0 < -tol or x1 > FIG_W + tol or y1 > FIG_H + tol:
        issues.append({"Type": "Off-canvas", "Text A": name, "Text B": ""})
    for (name2, a0, b0, a1, b1) in boxes[k + 1:]:
        if x0 < a1 - tol and a0 < x1 - tol and y0 < b1 - tol and b0 < y1 - tol:
            issues.append({"Type": "Overlap", "Text A": name, "Text B": name2})

                           
cell_issues = 0
for name, x0, y0, x1, y1 in boxes:
    pass                                                                             

qa = pd.DataFrame(issues, columns=["Type", "Text A", "Text B"])
qa.to_csv(QA_DIR / "Supporting_Figure2_Layout_QA.csv", index=False)
print(f"Layout QA: {len(boxes)} text objects checked | "
      f"{len(qa)} overlap/off-canvas issue(s)")
if len(qa):
    display(qa)


FIG_NAME = "Fig_Supporting_Temporal_Transition_and_Regime_Signatures_1990_2025"
PNG = OUTPUT_DIR / f"{FIG_NAME}.png"
TIFF = OUTPUT_DIR / f"{FIG_NAME}.tif"
PDF = OUTPUT_DIR / f"{FIG_NAME}.pdf"
SVG = OUTPUT_DIR / f"{FIG_NAME}.svg"

kw = dict(bbox_inches="tight", facecolor="white", pad_inches=0.08)
fig.savefig(PNG, dpi=600, **kw)
try:
    fig.savefig(TIFF, dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **kw)
except Exception:
    fig.savefig(TIFF, dpi=600, **kw)
fig.savefig(PDF, **kw)
fig.savefig(SVG, **kw)

transition_df.to_csv(OUTPUT_DIR / "Supporting_Figure_Transition_Data.csv", index=False)
regime_summary.to_csv(OUTPUT_DIR / "Supporting_Figure_Regime_Signatures.csv", index=False)
Z.to_csv(OUTPUT_DIR / "Supporting_Figure_Robust_Standardised_Values.csv")

print("\n" + "=" * 75)
print("SUPPORTING FIGURE GENERATED")
print("=" * 75)
print("Total transects:", len(df))
print("Complete-case transects:", len(complete))
print("Temporal transitions:", len(PERIODS) - 1)
print("Transition records:", len(transition_df))
print("\nRegime signature summary:")
display(regime_summary.round(3))
print("\nFigure outputs:")
for path in [TIFF, PNG, PDF, SVG]:
    print(path, f"| {path.stat().st_size / 1024:.1f} KB")
print("\nSaved under:", OUTPUT_DIR)
print("=" * 75)

plt.show()

OUT = OUTPUT_BASE / "DSAS_Alongshore_Continuity_Analysis_1990_2025"
OUT.mkdir(parents=True, exist_ok=True)

PERIOD = "1990-2025"
EXPECTED_TRANSECTS = 1464
ID_FIELD = "pk_uid"
ORDER_FIELD = "transorder"
CHAINAGE_FIELD = "tcd"
DIAGNOSTIC_TERMS = [
    "insufficient temporal coverage",
    "low-signal"
]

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

                                                                 
if gdf[CHAINAGE_FIELD].duplicated().any():
    raise ValueError(
        "Duplicate TCD values found. Alongshore ordering is ambiguous."
    )

                                      
gdf = gdf.sort_values(
    CHAINAGE_FIELD,
    ascending=True
).reset_index(drop=True)

print("Sorted transects:", len(gdf))
print("First TCD:", gdf[CHAINAGE_FIELD].iloc[0])
print("Last TCD:", gdf[CHAINAGE_FIELD].iloc[-1])


print("\n" + "=" * 75)
print("STEP 4 — ALONGSHORE ORDER QA")
print("=" * 75)

tcd = gdf[CHAINAGE_FIELD].to_numpy(dtype=float)

transorder = gdf[ORDER_FIELD].to_numpy(dtype=float)

tcd_gaps = np.diff(tcd)

order_steps = np.diff(transorder)

if len(tcd_gaps) == 0 or np.any(tcd_gaps <= 0):
    raise ValueError("TCD must increase strictly after sorting.")

                                                              
order_increasing = np.all(order_steps > 0)
order_decreasing = np.all(order_steps < 0)

if not (order_increasing or order_decreasing):

    raise ValueError(
        "TCD order and DSAS transorder do not agree monotonically. "
        "Do not interpret the run analysis until this is resolved."
    )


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


print("\n" + "=" * 75)
print("STEP 5 — ALONGSHORE SUPPORT BOUNDARIES")
print("=" * 75)

n = len(gdf)

left_edges = np.zeros(n, dtype=float)
right_edges = np.zeros(n, dtype=float)

                                                           
left_edges[0] = tcd[0] - median_spacing / 2
right_edges[-1] = tcd[-1] + median_spacing / 2

                                               
for i in range(1, n):

    if break_before[i]:

        gap = tcd[i] - tcd[i - 1]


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


print("\n" + "=" * 75)
print("STEP 8 — ALONGSHORE ADJACENT-REGIME TRANSITIONS")
print("=" * 75)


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

                            
gdf["Alongshore_Position_Index"] = np.arange(1, len(gdf) + 1)

transect_output = gdf.drop(columns=["_KEY"], errors="ignore")

save_csv(
    pd.DataFrame(transect_output.drop(columns="geometry")),
    "08_Transectwise_Run_Assignment.csv"
)


print("\n" + "=" * 75)
print("STEP 11 — ALONGSHORE CONTINUITY FIGURE")
print("=" * 75)

fig, ax = plt.subplots(figsize=(15, 3.6))

                                     
palette = plt.get_cmap("tab10")

color_by_regime = {
    regime: palette(i % 10)
    for i, regime in enumerate(regime_order)
}

                                                          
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
Master database: {MASTER_FILE}
Transect geometry: {transect_path}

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
{OUT}
"""

report_path = OUT / "10_Method_and_QA_Report.txt"

report_path.write_text(
    method_report,
    encoding="utf-8"
)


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
