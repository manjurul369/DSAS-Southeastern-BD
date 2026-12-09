"""Part A, step 6 - Manuscript Tables 2, 3 and 4 and Supplementary Tables S1 and S2.

Assembles the published tables from the DSAS 6.1 rate files and the outputs of steps a1, a3
and a5, so that every number in these tables can be traced to code:

  Table 2   Interval statistics of the seven 5-year DSAS runs (EPR, NSM, SCE from the DSAS rate
            files; erosion / unresolved / accretion counts from step a1).
  Table 3   Response regimes: counts, long-term LRR and its 90% CI class, threshold stability
            (step a1, all transects) and complete-case medians of the displacement indicators
            (step a3, transects with all seven intervals).
  Table 4   Alongshore continuity of the regimes (step a5).
  Table S1  Inventory of contiguous runs (step a5).
  Table S2  Alongshore adjacency matrix of regimes (step a5).

Inputs : data/dsas/CSV/*_transects_rates.csv and results/regimes/{01_tables, 04_figures,
         05_alongshore_continuity}
Outputs: results/regimes/07_manuscript_tables/Table_2.csv ... Table_S2.csv

Run from the repository root (after steps a1, a3 and a5):  python src/regimes/a6_manuscript_tables.py
"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, REGIMES_OUT, ensure  # noqa: E402

OUT = ensure(REGIMES_OUT / "07_manuscript_tables")
PERIODS = ["1990_1995", "1995_2000", "2000_2005", "2005_2010", "2010_2015", "2015_2020", "2020_2025"]
REGIME_ORDER = ["Persistent retreat", "Erosion-dominant oscillation", "Accretion-dominant oscillation",
                "Balanced oscillation", "Low-signal / uncertainty-dominated", "Insufficient temporal coverage"]
CODE = {"Insufficient temporal coverage": "I", "Accretion-dominant oscillation": "A", "Balanced oscillation": "B",
        "Erosion-dominant oscillation": "E", "Persistent retreat": "P", "Low-signal / uncertainty-dominated": "L"}


def pct(n, d):
    return f"{n:,} ({100 * n / d:.2f})"


def half_up(x, nd=1):
    """Round half away from zero (as in the published tables), e.g. 81.25 -> 81.3."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ------------------------------------------------------------------ Table 2
interval = pd.read_csv(REGIMES_OUT / "01_tables" / "03_Interval_Wise_Statistics.csv")
rows = []
for p, (_, s) in zip(PERIODS, interval.iterrows()):
    r = pd.read_csv(DSAS_DIR / "CSV" / f"{p}_transects_rates.csv")
    r.columns = [c.lower() for c in r.columns]
    epr = r["epr"].dropna()
    n = int(s["Valid_Transects"])
    assert n == len(epr), (p, n, len(epr))
    rows.append({"Period": p.replace("_", "–"), "Transects (n)": n,
                 "Mean EPR ± SD (m/year)": f"{epr.mean():.2f} ± {epr.std():.2f}",
                 "Max. accretion (m/year)": round(epr.max(), 2), "Max. erosion (m/year)": round(epr.min(), 2),
                 "Mean positive EPR (m/year)": round(epr[epr > 0].mean(), 2),
                 "Mean NSM (m)": round(r["nsm"].mean(), 2), "Mean SCE (m)": round(r["sce"].mean(), 2),
                 "Erosion n (%)": pct(int(s["Significant_Erosion_n"]), n),
                 "Unresolved n (%)": pct(int(s["Unresolved_n"]), n),
                 "Accretion n (%)": pct(int(s["Significant_Accretion_n"]), n)})
pd.DataFrame(rows).to_csv(OUT / "Table_2_interval_statistics.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table 3
db = pd.read_csv(REGIMES_OUT / "01_tables" / "01_Transectwise_Integrated_Response_Database.csv")
summ = pd.read_csv(REGIMES_OUT / "01_tables" / "02_Integrated_Response_Regime_Summary.csv").set_index("Response_Regime")
sig = pd.read_csv(REGIMES_OUT / "04_figures" / "Supporting_Figure_Regime_Signatures.csv").set_index("Regime")
stable_col = [c for c in summ.columns if c.startswith("Regime_Stable")][0]


def fmt(v, d=1):
    return "—" if pd.isna(v) else f"{v:.{d}f}"


def ci_class(lrr_status):
    s = lrr_status.astype(str).str.lower()
    e, a = 100 * s.str.contains("erosion").mean(), 100 * s.str.contains("accretion").mean()
    return e, a, 100 - e - a


rows = []
for reg in REGIME_ORDER:
    s, g = summ.loc[reg], sig.loc[reg]
    e, a = s["LongTerm_90CI_Erosion_Percent"], s["LongTerm_90CI_Accretion_Percent"]
    rows.append({"Response regime": reg, "Transects, n (%)": f"{int(s['Transects_n']):,} ({s['Share_Percent']:.1f})",
                 "7/7 complete, n": int(g["N_Complete"]),
                 "Median erosion / accretion frequency (%)": f"{fmt(g['EF_pct'])} / {fmt(g['AF_pct'])}",
                 "Median CED / CAD (m)": f"{fmt(1000 * g['CED_km'])} / {fmt(1000 * g['CAD_km'])}",
                 "Median NCD / GSM (m)": f"{fmt(1000 * g['NCD_km'])} / {fmt(1000 * g['GSM_km'])}",
                 "OI": fmt(g["OI"], 2), "RFI": fmt(g["RFI"], 2),
                 "Median LRR (m/yr)": f"{s['Median_LongTerm_LRR_m_yr']:.2f}",
                 "90% LRR CI: E/A/NS (%)": f"{e:.1f} / {a:.1f} / {100 - e - a:.1f}",
                 "Threshold stability (%)": f"{s[stable_col]:.1f}"})
cc = db[db["Valid_Intervals"] == 7]
e, a, ns = ci_class(db["LongTerm_LRR_90CI_Status"])
stable = 100 * db["Regime_Classification_Stable"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).mean()
rows.append({"Response regime": "All transects", "Transects, n (%)": f"{len(db):,} (100)", "7/7 complete, n": len(cc),
             "Median erosion / accretion frequency (%)":
                 f"{100 * cc['Erosion_Frequency'].median():.1f} / {100 * cc['Accretion_Frequency'].median():.1f}",
             "Median CED / CAD (m)": f"{cc['Cumulative_Erosion_Displacement_m'].median():.1f} / "
                                     f"{cc['Cumulative_Accretion_Displacement_m'].median():.1f}",
             "Median NCD / GSM (m)": f"{cc['Net_Significant_Displacement_m'].median():.1f} / "
                                     f"{cc['Gross_Significant_Mobility_m'].median():.1f}",
             "OI": f"{cc['Oscillation_Index'].median():.2f}", "RFI": f"{cc['Reversal_Frequency_Index'].median():.2f}",
             "Median LRR (m/yr)": f"{db['LongTerm_LRR'].median():.2f}",
             "90% LRR CI: E/A/NS (%)": f"{e:.1f} / {a:.1f} / {ns:.1f}", "Threshold stability (%)": f"{stable:.1f}"})
pd.DataFrame(rows).to_csv(OUT / "Table_3_response_regimes.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table 4
cont = REGIMES_OUT / "05_alongshore_continuity"
c = pd.read_csv(cont / "02_Regime_Continuity_Summary.csv", encoding="utf-8-sig")
c = c.sort_values("Total_Transects", ascending=False)
n_all, fp_all = c["Total_Transects"].sum(), c["Total_Alongshore_Footprint_km"].sum()
t4 = pd.DataFrame({
    "Response regime": c["Response_Regime"], "Runs (n)": c["Number_of_Continuous_Runs"],
    "Transects (n)": c["Total_Transects"], "Transects (%)": (100 * c["Total_Transects"] / n_all).round(2),
    "Alongshore footprint (km)": c["Total_Alongshore_Footprint_km"].round(3),
    "Footprint (%)": (100 * c["Total_Alongshore_Footprint_km"] / fp_all).round(2),
    "Median run footprint (km)": c["Median_Run_Length_km"].round(3),
    "IQR (km)": [f"{a:.3f}–{b:.3f}" for a, b in zip(c["Run_Length_Q1_km"], c["Run_Length_Q3_km"])],
    "Longest run (km)": c["Longest_Continuous_Run_km"].round(3),
    "Transects in longest run": c["Transects_in_Longest_Run"]})
total = {"Response regime": "Total", "Runs (n)": int(c["Number_of_Continuous_Runs"].sum()), "Transects (n)": int(n_all),
         "Transects (%)": 100.0, "Alongshore footprint (km)": round(fp_all, 3), "Footprint (%)": 100.0}
t4 = pd.concat([t4, pd.DataFrame([total])], ignore_index=True)
t4["Transects in longest run"] = t4["Transects in longest run"].astype("Int64")
t4.to_csv(OUT / "Table_4_alongshore_continuity.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table S1
runs = pd.read_csv(cont / "01_Alongshore_Continuous_Runs.csv", encoding="utf-8-sig")
s1 = pd.DataFrame({
    "Run ID": runs["Run_ID"].str.replace("RUN_", "", regex=False),
    "Regime": runs["Response_Regime"].map(CODE),
    "Transorder range": [f"{a}–{b}" for a, b in zip(runs["Start_Transorder"], runs["End_Transorder"])],
    "TCD range (km)": [f"{a / 1000:.3f}–{b / 1000:.3f}" for a, b in zip(runs["Start_TCD_m"], runs["End_TCD_m"])],
    "Transects (n)": runs["Transect_Count"], "Footprint (km)": runs["Alongshore_Footprint_km"].round(3)})
s1.to_csv(OUT / "Table_S1_contiguous_runs.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table S2
adj = pd.read_csv(cont / "04_Spatial_Transition_Counts.csv", encoding="utf-8-sig").set_index("Left_Regime")
order = list(CODE)
adj = adj.loc[order, order]
s2 = pd.DataFrame(index=[CODE[r] for r in order])
for col in order:
    s2[CODE[col]] = [f"{v} ({half_up(100 * v / adj.loc[r].sum())}%)" if v else "0" for r, v in adj[col].items()]
s2["Outgoing pairs"] = adj.sum(axis=1).to_numpy()
s2.loc["Total"] = [""] * len(order) + [int(adj.to_numpy().sum())]
s2.index.name = "From / To"
s2.to_csv(OUT / "Table_S2_adjacency_matrix.csv", encoding="utf-8-sig")

print("Manuscript tables written to", OUT)
for f in sorted(OUT.glob("*.csv")):
    print(" ", f.name)
