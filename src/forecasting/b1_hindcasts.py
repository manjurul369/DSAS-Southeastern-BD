"""Part B, step 1 - Leakage-free rolling-origin hindcasts (manuscript Sections 3.5 and 4.5).

  * Causality unit test: predictors and benchmarks at an origin are unchanged when every later
    shoreline is replaced by random numbers.
  * Rolling-origin hindcasts of the 8 statistical benchmarks, 7 machine-learning models and the
    equal-weight ensemble; model selection on the development folds only.
  * Held-out 2025 evaluation with a 4-km alongshore block bootstrap (Table 5, Table S7, Fig. 7).
  * Influence of the evaluation protocol on apparent accuracy (Table S8).

Inputs : data/dsas, data/dsas_forecast
Outputs: results/forecasting/01_hindcasts/   tables (csv) and figures (png 300 dpi + pdf)
         results/forecasting/hindcast_cache.pkl   hindcasts reused by steps b2 and b3

Run from the repository root:  python src/forecasting/b1_hindcasts.py      (about 10-20 min on a laptop)
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FORECAST_OUT, ensure  # noqa: E402

import dsas_data  # noqa: E402
import rolling_origin as L  # noqa: E402
import spatial_cv  # noqa: E402

OUT = ensure(FORECAST_OUT / "01_hindcasts")
CACHE = FORECAST_OUT / "hindcast_cache.pkl"

# short method names used in the manuscript tables and figures
LABEL = {"Persistence (no change)": "Persistence", "LRR (OLS, DSAS-type)": "LRR (DSAS-type)",
         "Kalman filter": "Kalman filter", "Recency-weighted LR": "Recency-weighted LR", "Damped trend": "Damped trend",
         "MLP (64-32) [5-yr]": "MLP", "ML ensemble (equal-weight mean) [5-yr]": "ML ensemble",
         "XGBoost [direct 10-yr]": "XGBoost (direct 10-yr)",
         "ML ensemble (equal-weight mean) [direct 10-yr]": "ML ensemble (direct 10-yr)",
         "ML ensemble (equal-weight mean) [recursive 5-yr]": "ML ensemble (recursive)",
         "MLP (64-32) [recursive 5-yr]": "MLP (recursive)"}
SHORT_MODEL = {"Random Forest": "RF", "Extra Trees": "ET", "HistGradientBoosting": "HGB", "XGBoost": "XGBoost",
               "LightGBM": "LightGBM"}


def is_ml(method):
    return any(k in method for k in ("ML", "XGBoost", "Forest", "Trees", "Boosting", "LightGBM", "SVR", "Ridge", "kNN"))


# ------------------------------------------------------------------ 1. data and causality test
master = dsas_data.load_dsas_data()
D = L.distance_matrix(master)
print("Transects:", len(master), "| shoreline epochs:", D.shape[1])

rng = np.random.default_rng(0)
for k in range(1, 7):
    D2 = D.copy()
    D2[:, k + 1:] = rng.normal(0, 1e4, D2[:, k + 1:].shape)
    assert L.build_features(D, k, master).equals(L.build_features(D2, k, master))
    a, b = L.baseline_predictions(D, k, 5), L.baseline_predictions(D2, k, 5)
    assert all(np.allclose(a[m], b[m], equal_nan=True) for m in a)
print("Causality unit test passed: no predictor or benchmark reads data after the forecast origin.")

# ------------------------------------------------------------------ 2. rolling-origin hindcasts
res, store = L.rolling_origin_evaluation(master, D)
res.to_csv(OUT / "rolling_origin_all_folds.csv", index=False)
sel = L.select_models(res)
sel.to_csv(OUT / "model_selection_development_vs_heldout_2025.csv", index=False)
fc = L.operational_forecasts(master, D)          # forecasts from the 2025 origin, used in steps b2 and b3

# ------------------------------------------------------------------ 3. held-out 2025: bootstrap CIs (Fig. 7, Table S7)
boot, pairs = L.heldout_bootstrap(store, sel)
boot.to_csv(OUT / "heldout_2025_bootstrap_CI.csv", index=False)
pairs.to_csv(OUT / "Table_S7_paired_bootstrap_differences.csv", index=False)

with open(CACHE, "wb") as f:
    pickle.dump({"res": res, "store": store, "sel": sel, "boot": boot, "fc": fc}, f)

# ------------------------------------------------------------------ 4. Table 5
KEY = {5: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter", "ML ensemble (equal-weight mean) [5-yr]"],
       10: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter",
            "ML ensemble (equal-weight mean) [recursive 5-yr]", "ML ensemble (equal-weight mean) [direct 10-yr]"],
       20: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter",
            "ML ensemble (equal-weight mean) [recursive 5-yr]"]}
rows = []
for H, methods in KEY.items():
    b = boot[boot.Horizon_yr == H].set_index("Method")
    dev = res[(res.Horizon_yr == H) & (res.Fold_role == "development")]
    for m in methods:
        r = res[(res.Horizon_yr == H) & (res.Target == L.TEST_TARGET) & (res.Method == m)].iloc[0]
        rows.append({"Horizon (yr)": H, "Origin → target": f"{L.TEST_TARGET - H}→{L.TEST_TARGET}",
                     "Method": LABEL[m], "Method (code)": m,
                     "RMSE (m) [95% CI]": f"{r.RMSE_m:.0f} [{b.loc[m, 'RMSE_lo95']:.0f}–{b.loc[m, 'RMSE_hi95']:.0f}]",
                     "MAE (m) [95% CI]": f"{r.MAE_m:.0f} [{b.loc[m, 'MAE_lo95']:.0f}–{b.loc[m, 'MAE_hi95']:.0f}]",
                     "Bias (m)": round(r.Bias_m), "Error SD (m)": round(r.ErrSD_m),
                     "R² position": round(r.R2_position, 2), "R² change": round(r.R2_change, 2),
                     "Skill vs persistence": round(r.Skill_vs_persistence, 2),
                     "Development-fold mean RMSE (m)": round(dev[dev.Method == m].RMSE_m.mean())})
pd.DataFrame(rows).to_csv(OUT / "Table_5_heldout_2025_performance.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 5. Table S8: evaluation protocols
lookahead = pd.concat([L.lookahead_leakage_demo(master, D, H) for H in (10, 20)], ignore_index=True)
free = res[(res.Target == L.TEST_TARGET) & res.Method.isin([
    "Random Forest [direct 10-yr]", "HistGradientBoosting [direct 10-yr]", "LightGBM [direct 10-yr]",
    "Random Forest [recursive 5-yr]", "HistGradientBoosting [recursive 5-yr]", "LightGBM [recursive 5-yr]"])]
free = free[~((free.Horizon_yr == 10) & free.Method.str.contains("recursive"))]
free = free.assign(Protocol="Leakage-free (training targets ≤ origin)")
cols = ["Horizon_yr", "Protocol", "Method", "MAE_m", "RMSE_m", "R2_position", "Skill_vs_persistence"]
cv = spatial_cv.spatial_block_cv(master)
cv.to_csv(OUT / "spatial_block_cv_2025.csv", index=False)
cv = cv.rename(columns={"Model": "Method"}).assign(Protocol="Spatial-block CV on the 2025 shoreline")
s8 = pd.concat([lookahead[cols], free[cols], cv[cols[:-1]]], ignore_index=True)
s8["Method"] = s8["Method"].replace(
    {f"{k} [direct 10-yr]": f"{v} (direct 10-yr)" for k, v in SHORT_MODEL.items()}).replace(
    {f"{k} [recursive 5-yr]": f"{v} (recursive)" for k, v in SHORT_MODEL.items()}).replace(SHORT_MODEL)
s8["Protocol"] = s8["Protocol"].str.replace("Look-ahead: training targets up to 2020",
                                            "Look-ahead (training targets up to 2020)", regex=False)
s8 = s8.sort_values(["Horizon_yr", "Protocol", "RMSE_m"]).round(3)
s8.to_csv(OUT / "Table_S8_evaluation_protocols.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 6. Fig. 7 and per-fold RMSE
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
for ax, (H, g), lab in zip(axes, boot.groupby("Horizon_yr"), "abc"):
    g = g.sort_values("RMSE", ascending=False).reset_index(drop=True)
    for i, r in g.iterrows():
        col = "#e8642c" if is_ml(r.Method) else "#2a78d6"
        ax.plot([r.RMSE_lo95, r.RMSE_hi95], [i, i], color=col, lw=2, alpha=.55)
        ax.plot(r.RMSE, i, "o" if is_ml(r.Method) else "s", color=col, ms=7)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([LABEL.get(m, m) + ("  ★" if s else "") for m, s in zip(g.Method, g.Dev_selected)], fontsize=9)
    ax.set_title(f"({lab}) {H}-year horizon ({L.TEST_TARGET - H}→{L.TEST_TARGET})", loc="left",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlabel("RMSE on held-out 2025 shoreline (m)")
    ax.grid(axis="x", alpha=.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.text(0.01, 0.0, "Points: RMSE; bars: 95% CI from a 4-km alongshore block bootstrap (2,000 resamples). "
         "Squares: statistical benchmarks; circles: machine learning. ★ model selected on development folds.",
         fontsize=8.5, color="#444")
fig.tight_layout(rect=(0, 0.04, 1, 1))
for e in ("png", "pdf"):
    fig.savefig(OUT / f"Fig7_heldout_2025_rmse_bootstrap.{e}", dpi=300, bbox_inches="tight")
plt.close(fig)

SHOW = {5: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter", "ML ensemble (equal-weight mean) [5-yr]"],
        10: KEY[10], 20: KEY[20]}
COL = {"Persistence": "#7f7f7f", "LRR (DSAS-type)": "#2a78d6", "Kalman filter": "#f2a541", "ML ensemble": "#1baf7a",
       "ML ensemble (recursive)": "#1baf7a", "ML ensemble (direct 10-yr)": "#a23fb5"}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
for ax, H, lab in zip(axes, (5, 10, 20), "abc"):
    for m in SHOW[H]:
        g = res[(res.Horizon_yr == H) & (res.Method == m)].sort_values("Target")
        ax.plot(g.Target, g.RMSE_m, "-o", color=COL[LABEL[m]], lw=2, label=LABEL[m])
    ax.axvspan(2022.5, 2027.5, color="#d9d9d9", alpha=.5, lw=0)
    ax.set_title(f"({lab}) {H}-year horizon", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Target year (shaded: held-out 2025)")
    ax.set_xticks(sorted(res[res.Horizon_yr == H].Target.unique()))
    ax.grid(alpha=.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc={5: "lower left", 10: "upper left", 20: "lower right"}[H])
axes[0].set_ylabel("RMSE (m)")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(OUT / f"rolling_origin_rmse_by_fold.{e}", dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nDevelopment-selected model per horizon:")
print(sel.groupby("Horizon_yr").head(1)[["Horizon_yr", "Method", "dev_mean_RMSE", "test2025_RMSE_m"]].to_string(index=False))
print("\nOutputs written to", OUT)
