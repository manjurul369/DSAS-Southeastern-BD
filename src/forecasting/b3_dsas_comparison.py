"""Part B, step 3 - Machine-learning ensemble versus DSAS 6.1 Kalman-filter forecasts
(manuscript Sections 3.7 and 4.7).

  * Coastal zones and their characteristics (Table S5, Fig. S3).
  * Alongshore autocorrelation of the hindcast errors, basis of the 4-km bootstrap block (Fig. S2),
    and sensitivity of the bootstrap CIs to the block length.
  * DSAS 6.1 emulator fidelity (Table S6) and out-of-time coverage of the DSAS-type uncertainty.
  * Forward comparison (direction agreement, zone change, erosion / accretion areas), Fig. 10 and
    the summary Table 7.

Inputs : data/dsas, data/dsas_forecast, results/forecasting/hindcast_cache.pkl (step b1),
         results/forecasting/02_projections/Table_S9_error_distribution_and_coverage.csv (step b2)
Outputs: results/forecasting/03_dsas_comparison/

Run from the repository root (after steps b1 and b2):  python src/forecasting/b3_dsas_comparison.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FORECAST_OUT, ensure  # noqa: E402

import dsas_comparison as C  # noqa: E402
import dsas_data  # noqa: E402
import rolling_origin as L  # noqa: E402
import uncertainty as U  # noqa: E402

OUT = ensure(FORECAST_OUT / "03_dsas_comparison")
with open(FORECAST_OUT / "hindcast_cache.pkl", "rb") as f:
    cache = pickle.load(f)
res, store, fc, boot = cache["res"], cache["store"], cache["fc"], cache["boot"]

master = dsas_data.load_dsas_data()
D = L.distance_matrix(master)
Q = U.build(master, D, store, fc)

R = C.run(master, D, store, fc, Q, boot, OUT, OUT)
C.run_supp_figs(master, R["acf"], OUT)
print("Zones differ in 1990-2025 LRR: Kruskal-Wallis H = %.1f, p = %.2e" % R["kruskal"])

# ------------------------------------------------------------------ Table 7
YEARS = {5: 2030, 10: 2035, 20: 2045}
LRR, ML = "LRR (OLS, DSAS-type)", {H: U.ml_key(H) for H in YEARS}
s9 = pd.read_csv(FORECAST_OUT / "02_projections" / "Table_S9_error_distribution_and_coverage.csv")
cov_col = [c for c in s9.columns if c.startswith("Coverage")][0]
cov = R["cov"][R["cov"]["Fold"] == "held-out"].set_index("Horizon (yr)")
area = R["area"][R["area"]["Zone"] == "Coast-wide"].set_index(["Target year", "Method"])
agree = R["agree"][R["agree"]["ML forecast"] == "ML ensemble"].set_index("Target year")
unc = R["unc"].set_index("Target year")
DEL, BND, MLE = "DSAS 6.1 (as delivered)", "DSAS 6.1 (bounded at −150 m)", "ML ensemble"


def ci(H, m):
    r = boot[(boot.Horizon_yr == H) & (boot.Method == m)].iloc[0]
    return f"{r.RMSE:.0f} [{r.RMSE_lo95:.0f}–{r.RMSE_hi95:.0f}]"


def skill(H, m):
    return res[(res.Horizon_yr == H) & (res.Target == L.TEST_TARGET) & (res.Method == m)].iloc[0].Skill_vs_persistence


def sgn(v):
    return f"{v:+,.0f}".replace("-", "−")


def num(v):
    return f"{v:,.0f}".replace("-", "−")


rows = [
    ("Hindcast, 2025 (out of time)", "RMSE, DSAS-type (m) [95% CI]", lambda H, y: ci(H, LRR)),
    ("", "RMSE, ML ensemble (m) [95% CI]", lambda H, y: ci(H, ML[H])),
    ("", "Skill vs persistence, DSAS-type / ML",
     lambda H, y: f"{skill(H, LRR):.2f} / {skill(H, ML[H]):.2f}".replace("-", "−")),
    ("", "Interval coverage (%), DSAS-type ±U / ML 90% PI",
     lambda H, y: f"{cov.loc[H, 'Coverage of DSAS-type ±U (%)']:.1f} / "
                  f"{s9[(s9['Horizon (yr)'] == H) & (s9.Method == 'ML ensemble')][cov_col].iloc[0]:.1f}"),
    ("Forecast, coast-wide", "Mean change (m), DSAS 6.1 as delivered / bounded",
     lambda H, y: f"{sgn(area.loc[(y, DEL), 'Mean change (m)'])} / {sgn(area.loc[(y, BND), 'Mean change (m)'])}"),
    ("", "Mean change (m), ML ensemble", lambda H, y: sgn(area.loc[(y, MLE), "Mean change (m)"])),
    ("", "Erosion / accretion area (ha), DSAS 6.1 (bounded)",
     lambda H, y: f"{num(area.loc[(y, BND), 'Erosion area (ha)'])} / {num(area.loc[(y, BND), 'Accretion area (ha)'])}"),
    ("", "Erosion / accretion area (ha), ML ensemble",
     lambda H, y: f"{num(area.loc[(y, MLE), 'Erosion area (ha)'])} / {num(area.loc[(y, MLE), 'Accretion area (ha)'])}"),
    ("", "Net land change (ha), DSAS 6.1 (bounded) / ML",
     lambda H, y: f"{sgn(area.loc[(y, BND), 'Net land change (ha)'])} / {sgn(area.loc[(y, MLE), 'Net land change (ha)'])}"),
    ("", "Median uncertainty (±m), DSAS 6.1 reported / ML 90% PI",
     lambda H, y: f"{unc.loc[y].iloc[0]:.0f} / {unc.loc[y].iloc[2]:.0f}"),
    ("Agreement, transect level", "Pearson r of change", lambda H, y: f"{agree.loc[y, 'Pearson r (change)']:.2f}".replace("-", "−")),
    ("", "Same direction / opposite direction (%)",
     lambda H, y: f"{agree.loc[y, 'Both erosion (%)'] + agree.loc[y, 'Both accretion (%)']:.1f} / "
                  f"{agree.loc[y, 'DSAS accretion, ML erosion (%)'] + agree.loc[y, 'DSAS erosion, ML accretion (%)']:.1f}"),
]
t7 = pd.DataFrame([{"Aspect": a, "Metric": m, **{f"{H} yr / {y}": f(H, y) for H, y in YEARS.items()}}
                   for a, m, f in rows])
t7.to_csv(OUT / "Table_7_ML_vs_DSAS61_summary.csv", index=False, encoding="utf-8-sig")
print(t7.to_string(index=False))
print("\nOutputs written to", OUT)
