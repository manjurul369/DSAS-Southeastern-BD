"""Part B, step 2 - Projections to 2030, 2035 and 2045 with empirical prediction intervals
(manuscript Sections 3.6 and 4.6).

  * Predictive quantiles of LRR (DSAS-type), the Kalman filter and the ML ensemble from the pooled
    out-of-time errors of step b1 (Eqs. 20-21); probability of retreat > 100 m.
  * Table 6 (zone-mean projected change), Table S9 (error distributions and interval coverage),
    Table S10 (coastline with P(retreat > 100 m) >= 0.5 and potential erosion / accretion areas).
  * Fig. 8 (zone fan charts), Fig. 9 (alongshore change bands), Fig. S4 (retreat probability and
    CDFs), Fig. S5 (2045 forecast bands in plan view).
  * Per-transect forecast quantiles for GIS (EPSG:32646 coordinates can be rebuilt from x0_base,
    y0_base, ux, uy and the distance: x = x0_base - d * ux, y = y0_base - d * uy).

Inputs : data/dsas, results/forecasting/hindcast_cache.pkl (step b1)
Outputs: results/forecasting/02_projections/

Run from the repository root (after step b1):  python src/forecasting/b2_projections.py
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
import uncertainty as U  # noqa: E402
import zones as ZM  # noqa: E402

OUT = ensure(FORECAST_OUT / "02_projections")
with open(FORECAST_OUT / "hindcast_cache.pkl", "rb") as f:
    C = pickle.load(f)
res, store, fc = C["res"], C["store"], C["fc"]

master = dsas_data.load_dsas_data()
D = L.distance_matrix(master)
Q = U.build(master, D, store, fc)
t = master["transorder"].to_numpy()
d25 = master["dist_2025"].to_numpy()
zones = master["coastal_zone"].astype(str).to_numpy()
ZN, ZS = ZM.NAMES, ZM.SHORT
ZONES_ALL = list(zip(ZN, ZS)) + [(None, "Coast-wide")]


def zone_mask(z):
    return np.ones(len(t), bool) if z is None else zones == z


plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5, "lines.linewidth": 1.6,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False})
CB, CO, CA = "#2a78d6", "#eb6834", "#1baf7a"
OBS, MUT = "#0b0b0b", "#8a8984"
HSEQ = {2030: "#9cc3ef", 2035: "#2a78d6", 2045: "#0f3f80"}
MCOL = {"LRR (DSAS-type)": CB, "ML ensemble": CO}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 8: zone fan charts
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for ax, (zname, zlab) in zip(axes, list(zip(ZN, ZS)) + [(None, "Coast-wide (73 km)")]):
    msk = zone_mask(zname)
    obs_mean = np.nanmean(D[msk], axis=0)
    ax.plot(L.EPOCHS, obs_mean, "o-", color=OBS, ms=4, lw=1.2, label="Observed (zone mean)")
    xs = [2025] + list(U.HZ.values())
    for lab, col in MCOL.items():
        def zm(key):
            return [obs_mean[-1]] + [np.mean(Q[(lab, y)][key][msk]) for y in U.HZ.values()]
        ax.fill_between(xs, zm("P05"), zm("P95"), color=col, alpha=0.13, lw=0)
        ax.fill_between(xs, zm("P25"), zm("P75"), color=col, alpha=0.28, lw=0)
        ax.plot(xs, zm("point"), "-", color=col, marker="s", ms=3.5, label=f"{lab} forecast")
    ax.axvline(2025, color=MUT, lw=0.8, ls=":")
    ax.set_title(zlab)
    ax.set_xticks([1990, 2005, 2025, 2045])
axes[0].set_ylabel("Mean distance from baseline (m)\n(more negative = landward)")
axes[0].legend(fontsize=7, loc="lower left")
fig.text(0.5, -0.04, "Shaded bands: 50% (dark) and 90% (light) empirical prediction intervals from leakage-free "
         "hindcast errors", ha="center", color=MUT, fontsize=8)
plt.tight_layout()
save(fig, "Fig8_zone_fan_charts")

# ------------------------------------------------------------------ Fig. 9: alongshore change bands
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for ax, (H, yr), lab in zip(axes, U.HZ.items(), "abc"):
    for m, col in MCOL.items():
        q = Q[(m, yr)]
        ax.fill_between(t, q["P05"] - d25, q["P95"] - d25, color=col, alpha=0.12, lw=0)
        ax.fill_between(t, q["P25"] - d25, q["P75"] - d25, color=col, alpha=0.25, lw=0)
        ax.plot(t, q["point"] - d25, color=col, lw=1.1, label=f"{m}: forecast, 50% & 90% PI")
    ax.plot(t, master[f"arcgis_signed_dist_{yr}"] - d25, color=CA, lw=0.9, ls="--", label="DSAS 6.1 forecast")
    ax.axhline(0, color=OBS, lw=0.7)
    for b in ZM.PLOT_BREAKS:
        ax.axvline(b, color=MUT, lw=0.6, ls=":")
    ax.set_ylim(-1300, 1300)
    ax.set_ylabel(f"Change 2025→{yr} (m)\n+ seaward / − landward")
    ax.set_title(f"({lab}) {H}-year forecast ({yr})")
for x, zl in zip([175, 550, 925, 1282], ZS):
    axes[0].text(x, 1180, zl, ha="center", fontsize=7.5, color=MUT)
axes[0].legend(fontsize=7.5, ncol=3, loc="lower left")
axes[-1].set_xlabel("Transect number (north → south, 50 m spacing)")
plt.tight_layout()
save(fig, "Fig9_alongshore_change_bands")

# ------------------------------------------------------------------ Fig. S4: retreat probability and CDFs
fig = plt.figure(figsize=(14, 6.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
ax = fig.add_subplot(gs[0, :])
for yr in U.HZ.values():
    p = pd.Series(Q[("LRR (DSAS-type)", yr)]["P_retreat_gt100"]).rolling(9, center=True, min_periods=1).mean()
    ax.plot(t, p, color=HSEQ[yr], lw=1.4, label=f"{yr}")
for b in ZM.PLOT_BREAKS:
    ax.axvline(b, color=MUT, lw=0.6, ls=":")
ax.axhline(0.5, color=MUT, lw=0.7, ls="--")
ax.set_ylim(0, 1)
ax.set_ylabel("P(retreat > 100 m)")
ax.set_xlabel("Transect number (north → south)")
ax.set_title("(a) Probability of >100 m landward retreat relative to 2025: LRR (DSAS-type), 9-transect running mean")
ax.legend(title="Target year", ncol=3, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.0))
for j, lab in enumerate(["LRR (DSAS-type)", "ML ensemble", "Kalman"]):
    a = fig.add_subplot(gs[1, j])
    for yr in U.HZ.values():
        ch = np.sort(Q[(lab, yr)]["P50"] - d25)
        a.plot(ch, np.arange(1, len(ch) + 1) / len(ch), color=HSEQ[yr], lw=1.6, label=str(yr))
    a.axvline(0, color=OBS, lw=0.7)
    a.axvline(-100, color=MUT, lw=0.7, ls="--")
    a.set_xlim(-1200, 800)
    a.set_xlabel("Projected change from 2025 (m), predictive median")
    a.set_title(f"({'bcd'[j]}) CDF across transects: {lab.replace('Kalman', 'Kalman filter')}")
    if j == 0:
        a.set_ylabel("Cumulative fraction of coastline")
plt.tight_layout()
save(fig, "FigS4_retreat_probability_and_CDF")


# ------------------------------------------------------------------ Fig. S5: 2045 forecast bands in plan view
def xy(dist):
    return (master["x0_base"].to_numpy() - dist * master["ux"].to_numpy(),
            master["y0_base"].to_numpy() - dist * master["uy"].to_numpy())


fig, axes = plt.subplots(1, 3, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
q, qm = Q[("LRR (DSAS-type)", 2045)], Q[("ML ensemble", 2045)]
windows = [(1, 1464, "(a) Full corridor"), (1, 274, "(b) Zone 1 Mirsharai (T1–274)"),
           (1063, 1464, "(c) Zone 4 Chattogram–Patenga (T1063–1464)")]
for ax, (a, b, ttl) in zip(axes, windows):
    m = (t >= a) & (t <= b)
    for qq, col, lab in [(q, CB, "LRR (DSAS-type) 2045, 90% PI"), (qm, CO, "ML ensemble 2045, 90% PI")]:
        x1, y1 = xy(qq["P05"])
        x2, y2 = xy(qq["P95"])
        ok = m & ~np.isnan(x1) & ~np.isnan(x2)
        ax.fill(np.r_[x1[ok], x2[ok][::-1]] / 1e3, np.r_[y1[ok], y2[ok][::-1]] / 1e3, color=col, alpha=0.18, lw=0,
                label=lab)
        xp, yp = xy(qq["point"])
        ax.plot(xp[ok] / 1e3, yp[ok] / 1e3, color=col, lw=1)
    x0, y0 = xy(d25)
    ax.plot(x0[m] / 1e3, y0[m] / 1e3, color=OBS, lw=1.1, label="Observed 2025 shoreline")
    xb, yb = master["x0_base"].to_numpy(), master["y0_base"].to_numpy()
    ax.plot(xb[m] / 1e3, yb[m] / 1e3, color=MUT, lw=0.8, ls=":", label="DSAS baseline")
    ax.set_aspect("equal")
    ax.set_title(ttl)
    ax.set_xlabel("Easting (km, UTM 46N)")
axes[0].set_ylabel("Northing (km, UTM 46N)")
axes[1].legend(fontsize=7.5, loc="lower left")
plt.tight_layout()
save(fig, "FigS5_map_2045_forecast_band")

# ------------------------------------------------------------------ Table S9: error distributions and coverage
rows = []
for H in (5, 10, 20):
    methods = [("LRR (DSAS-type)", U.LRR), ("ML ensemble", U.ml_key(H)), ("Kalman filter", U.KAL)]
    if H == 10:
        methods.append(("ML ensemble (direct 10-yr)", U.ml_key(10, True)))
    for lab, m in methods:
        e = U.residuals(store, m, H)
        dev = np.sort(np.concatenate([s["y"] - s["preds"][m] for (h, o), s in store.items()
                                      if h == H and o + h != L.TEST_TARGET]))
        s = store[(H, L.TEST_TARGET - H)]
        et = s["y"] - s["preds"][m]
        lo, hi = np.quantile(dev, [0.05, 0.95])
        rows.append({"Horizon (yr)": H, "Method": lab, "N errors (all folds)": len(e),
                     "Error P05 (m)": round(np.quantile(e, .05)), "P25": round(np.quantile(e, .25)),
                     "Median": round(np.quantile(e, .5)), "P75": round(np.quantile(e, .75)),
                     "P95": round(np.quantile(e, .95)),
                     "90% PI width (m)": round(np.quantile(e, .95) - np.quantile(e, .05)),
                     "Coverage of development-fold 90% PI on held-out 2025 (%)": round(100 * np.mean((et >= lo) & (et <= hi)), 1)})
pd.DataFrame(rows).to_csv(OUT / "Table_S9_error_distribution_and_coverage.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table 6: zone-mean projected change
QLAB = {"LRR (DSAS-type)": "LRR (DSAS-type)", "ML ensemble": "ML ensemble",
        "ML ensemble direct-10": "ML ensemble (direct 10-yr)"}
rows = []
for H, yr in U.HZ.items():
    for lab in ["LRR (DSAS-type)", "ML ensemble"] + (["ML ensemble direct-10"] if H == 10 else []):
        q = Q[(lab, yr)]
        r = {"Target year": yr, "Method": QLAB[lab]}
        for z, zl in ZONES_ALL:
            m = zone_mask(z)
            r[zl] = (f"{np.mean(q['point'][m] - d25[m]):+.0f} [{np.mean(q['P05'][m] - d25[m]):+.0f}, "
                     f"{np.mean(q['P95'][m] - d25[m]):+.0f}]")
        rows.append(r)
    r = {"Target year": yr, "Method": "DSAS 6.1"}
    for z, zl in ZONES_ALL:
        m = zone_mask(z)
        r[zl] = (f"{np.nanmean(master[f'arcgis_signed_dist_{yr}'].to_numpy()[m] - d25[m]):+.0f} "
                 f"(±{np.nanmean(master[f'arcgis_unc_{yr}'].to_numpy()[m]):.0f})")
    rows.append(r)
t6 = pd.DataFrame(rows)
for c in t6.columns[2:]:
    t6[c] = t6[c].str.replace("-", "−", regex=False)
t6.to_csv(OUT / "Table_6_zone_projected_change.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table S10: critical retreat and areas
rows = []
for H, yr in U.HZ.items():
    for lab in ["LRR (DSAS-type)", "ML ensemble"] + (["ML ensemble direct-10"] if H == 10 else []):
        q = Q[(lab, yr)]
        for z, zl in ZONES_ALL:
            m = zone_mask(z)

            def area(key, sign):
                c = q[key][m] - d25[m]
                c = c[c < 0] if sign < 0 else c[c > 0]
                return abs(c.sum()) * L.TRANSECT_SPACING / 1e4

            pr = q["P_retreat_gt100"][m]
            rows.append({"Target year": yr, "Method": QLAB[lab], "Zone": zl,
                         "Coast with P(retreat>100 m) ≥ 0.5 (km)": round((pr >= 0.5).sum() * 0.05, 1),
                         "Share of zone (%)": round(100 * (pr >= 0.5).mean(), 1),
                         "Expected length retreating >100 m (km)": round(pr.sum() * 0.05, 1),
                         "Erosion area, point forecast [P95–P05 scenarios] (ha)":
                             f"{area('point', -1):.0f} [{area('P95', -1):.0f}–{area('P05', -1):.0f}]",
                         "Accretion area, point forecast [P05–P95 scenarios] (ha)":
                             f"{area('point', 1):.0f} [{area('P05', 1):.0f}–{area('P95', 1):.0f}]"})
pd.DataFrame(rows).to_csv(OUT / "Table_S10_critical_retreat_and_area.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ per-transect forecast quantiles (GIS)
ex = master[["transorder", "tcd", "coastal_zone", "x0_base", "y0_base", "ux", "uy", "dist_2025"]].copy()
for (lab, yr), q in Q.items():
    tag = lab.replace(" (DSAS-type)", "").replace(" ", "_").replace("-", "")
    for k in ["point", "P05", "P25", "P50", "P75", "P95", "P_retreat_gt100", "P_advance_gt100"]:
        ex[f"{tag}_{yr}_{k}"] = np.round(q[k], 3)
for yr in U.HZ.values():
    ex[f"DSAS61_{yr}_signed_dist"] = master[f"arcgis_signed_dist_{yr}"].round(3)
    ex[f"DSAS61_{yr}_uncertainty"] = master[f"arcgis_unc_{yr}"].round(3)
ex.to_csv(OUT / "per_transect_forecast_quantiles.csv", index=False)

print("Outputs written to", OUT)
for f in sorted(OUT.iterdir()):
    print(" ", f.name)
