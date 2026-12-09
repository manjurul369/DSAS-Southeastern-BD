"""Check the regenerated outputs against the values printed in the manuscript.

Run from the repository root after run_all.py:  python verify_results.py
Exit status 0 if every check passes, 1 otherwise. Parts that have not been run are reported as missing.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
A = ROOT / "results" / "regimes" / "07_manuscript_tables"
B = ROOT / "results" / "forecasting"

passed, failed, missing = 0, [], []


def check(label, got, expected):
    global passed
    if str(got).strip() == str(expected).strip():
        passed += 1
    else:
        failed.append(f"{label}: expected {expected!r}, got {got!r}")


def load(path, **kw):
    if not path.exists():
        missing.append(str(path.relative_to(ROOT)))
        return None
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


# ---------------------------------------------------------------- Table 2 (mean EPR ± SD; erosion transects)
t = load(A / "Table_2_interval_statistics.csv")
if t is not None:
    exp = {"1990–1995": ("-21.85 ± 50.00", "1,151 (81.29)"), "1995–2000": ("15.31 ± 33.73", "473 (33.24)"),
           "2000–2005": ("36.00 ± 54.85", "121 (8.44)"), "2005–2010": ("-67.57 ± 43.38", "1,412 (97.99)"),
           "2010–2015": ("70.35 ± 72.31", "144 (9.99)"), "2015–2020": ("-64.16 ± 39.87", "1,408 (96.17)"),
           "2020–2025": ("-3.65 ± 31.53", "933 (63.73)")}
    t = t.set_index("Period")
    for p, (epr, ero) in exp.items():
        check(f"Table 2 {p} mean EPR", t.loc[p, "Mean EPR ± SD (m/year)"], epr)
        check(f"Table 2 {p} erosion", t.loc[p, "Erosion n (%)"], ero)

# ---------------------------------------------------------------- Table 3 (counts, median LRR, threshold stability)
t = load(A / "Table_3_response_regimes.csv")
if t is not None:
    t = t.set_index("Response regime")
    exp = {"Persistent retreat": ("140 (9.6)", "-18.17", "94.3"),
           "Erosion-dominant oscillation": ("715 (48.8)", "-11.11", "100.0"),
           "Accretion-dominant oscillation": ("248 (16.9)", "31.19", "100.0"),
           "Balanced oscillation": ("315 (21.5)", "-2.03", "100.0"),
           "Low-signal / uncertainty-dominated": ("16 (1.1)", "-2.01", "100.0"),
           "Insufficient temporal coverage": ("30 (2.0)", "34.86", "100.0"),
           "All transects": ("1,464 (100)", "-8.92", "99.5")}
    for r, (n, lrr, st) in exp.items():
        check(f"Table 3 {r} n", t.loc[r, "Transects, n (%)"], n)
        check(f"Table 3 {r} median LRR", t.loc[r, "Median LRR (m/yr)"], lrr)
        check(f"Table 3 {r} threshold stability", t.loc[r, "Threshold stability (%)"], st)
    check("Table 3 All transects CI classes", t.loc["All transects", "90% LRR CI: E/A/NS (%)"], "47.1 / 15.2 / 37.6")

# ---------------------------------------------------------------- Table 4, S1, S2
t = load(A / "Table_4_alongshore_continuity.csv")
if t is not None:
    tot = t[t["Response regime"] == "Total"].iloc[0]
    check("Table 4 total runs", int(tot["Runs (n)"]), 51)
    check("Table 4 total footprint (km)", f"{tot['Alongshore footprint (km)']:.3f}", "73.199")
    e = t[t["Response regime"] == "Erosion-dominant oscillation"].iloc[0]
    check("Table 4 erosion-dominant longest run (km)", e["Longest run (km)"], 10.3)
t = load(A / "Table_S1_contiguous_runs.csv")
if t is not None:
    check("Table S1 number of runs", len(t), 51)
t = load(A / "Table_S2_adjacency_matrix.csv")
if t is not None:
    check("Table S2 adjacent pairs", t.iloc[-1]["Outgoing pairs"], 1463)
    check("Table S2 L→L", t.set_index("From / To").loc["L", "L"], "13 (81.3%)")

# ---------------------------------------------------------------- Table 5
t = load(B / "01_hindcasts" / "Table_5_heldout_2025_performance.csv")
if t is not None:
    exp = [(5, "Persistence", "159 [85–225]"), (5, "LRR (DSAS-type)", "224 [173–273]"),
           (5, "Kalman filter", "180 [128–233]"), (5, "ML ensemble", "273 [176–358]"),
           (10, "Persistence", "413 [338–486]"), (10, "LRR (DSAS-type)", "335 [259–404]"),
           (10, "Kalman filter", "347 [273–417]"), (10, "ML ensemble (recursive)", "214 [142–273]"),
           (10, "ML ensemble (direct 10-yr)", "240 [161–319]"),
           (20, "Persistence", "532 [443–620]"), (20, "LRR (DSAS-type)", "461 [365–548]"),
           (20, "Kalman filter", "465 [371–551]"), (20, "ML ensemble (recursive)", "574 [465–687]")]
    t = t.set_index(["Horizon (yr)", "Method"])
    for H, m, rmse in exp:
        check(f"Table 5 {H} yr {m} RMSE", t.loc[(H, m), "RMSE (m) [95% CI]"], rmse)
    check("Table 5 10 yr ML ensemble (recursive) skill", t.loc[(10, "ML ensemble (recursive)"), "Skill vs persistence"], 0.73)

# ---------------------------------------------------------------- Table S8 (selected rows)
t = load(B / "01_hindcasts" / "Table_S8_evaluation_protocols.csv")
if t is not None:
    t = t.set_index(["Horizon_yr", "Protocol", "Method"])
    exp = [(5, "Spatial-block CV on the 2025 shoreline", "ET", 35), (20, "Spatial-block CV on the 2025 shoreline", "XGBoost", 52),
           (10, "Leakage-free (training targets ≤ origin)", "RF (direct 10-yr)", 280),
           (10, "Look-ahead (training targets up to 2020)", "RF", 225),
           (20, "Leakage-free (training targets ≤ origin)", "LightGBM (recursive)", 575),
           (20, "Look-ahead (training targets up to 2020)", "LightGBM", 305)]
    for H, p, m, rmse in exp:
        check(f"Table S8 {H} yr {p} {m}", round(t.loc[(H, p, m), "RMSE_m"]), rmse)

# ---------------------------------------------------------------- Table 6 (coast-wide)
t = load(B / "02_projections" / "Table_6_zone_projected_change.csv")
if t is not None:
    t = t.set_index(["Target year", "Method"])
    exp = [(2030, "LRR (DSAS-type)", "+54 [−476, +353]"), (2030, "ML ensemble", "−106 [−863, +399]"),
           (2030, "DSAS 6.1", "+65 (±296)"), (2035, "ML ensemble (direct 10-yr)", "−237 [−656, +93]"),
           (2045, "LRR (DSAS-type)", "−69 [−836, +372]"), (2045, "ML ensemble", "−285 [−1250, −55]"),
           (2045, "DSAS 6.1", "+24 (±458)")]
    for y, m, v in exp:
        check(f"Table 6 {y} {m} coast-wide", t.loc[(y, m), "Coast-wide"], v)

# ---------------------------------------------------------------- Table 7
t = load(B / "03_dsas_comparison" / "Table_7_ML_vs_DSAS61_summary.csv")
if t is not None:
    exp = {"RMSE, DSAS-type (m) [95% CI]": ["224 [173–273]", "335 [259–404]", "461 [365–548]"],
           "RMSE, ML ensemble (m) [95% CI]": ["273 [176–358]", "214 [142–273]", "574 [465–687]"],
           "Skill vs persistence, DSAS-type / ML": ["−0.99 / −1.96", "0.34 / 0.73", "0.25 / −0.16"],
           "Interval coverage (%), DSAS-type ±U / ML 90% PI": ["82.2 / 96.7", "69.6 / 95.4", "92.7 / 93.6"],
           "Mean change (m), DSAS 6.1 as delivered / bounded": ["+65 / +49", "+51 / +11", "+24 / −75"],
           "Mean change (m), ML ensemble": ["−106", "−219", "−285"],
           "Erosion / accretion area (ha), DSAS 6.1 (bounded)": ["197 / 558", "421 / 501", "1,023 / 476"],
           "Erosion / accretion area (ha), ML ensemble": ["839 / 62", "1,612 / 7", "2,149 / 60"],
           "Net land change (ha), DSAS 6.1 (bounded) / ML": ["+360 / −777", "+79 / −1,605", "−548 / −2,089"],
           "Median uncertainty (±m), DSAS 6.1 reported / ML 90% PI": ["224 / 660", "262 / 453", "340 / 597"],
           "Pearson r of change": ["0.27", "−0.10", "−0.19"],
           "Same direction / opposite direction (%)": ["44.7 / 45.1", "43.3 / 41.0", "60.8 / 31.0"]}
    t = t.set_index("Metric")
    for metric, vals in exp.items():
        for col, v in zip(t.columns[1:], vals):
            check(f"Table 7 {metric} {col}", t.loc[metric, col], v)

# ---------------------------------------------------------------- Table S6 (emulator fidelity)
t = load(B / "03_dsas_comparison" / "Table_S6_DSAS61_emulator_fidelity.csv")
if t is not None:
    for _, r in t.iterrows():
        check(f"Table S6 {int(r['Target year'])} transects", int(r["Transects"]), 1457)
    check("Table S6 position r range", f"{t['Position: r'].min():.3f}–{t['Position: r'].max():.3f}", "0.993–0.996")
    check("Table S6 median |diff| range", f"{t['Position: median |diff| (m)'].min():.1f}–"
                                          f"{t['Position: median |diff| (m)'].max():.1f}", "14.8–31.0")

print(f"{passed} checks passed, {len(failed)} failed, {len(missing)} output files missing.")
for f in failed:
    print("  FAIL ", f)
for m in missing:
    print("  MISSING ", m, "(run the corresponding step first)")
sys.exit(0 if not failed and not missing else 1)
