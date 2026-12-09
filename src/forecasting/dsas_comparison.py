# -*- coding: utf-8 -*-
"""
Comparison of the machine-learning (ML) ensemble with the DSAS 6.1 Kalman-filter forecasts
(manuscript Section 3.7, Table 7, Tables S5-S6, Fig. 10, Figs. S2-S3), and the diagnostics behind
two methodological choices (coastal zones; 4-km bootstrap block length).

  * DSAS 6.1 emulation: LRR extrapolated to the DSAS forecast dates with uncertainty
    U = k * sqrt(LSE^2 + (LCI90 * h)^2), k fitted to the delivered values (Eq. 23, Table S6).
  * Out-of-time coverage of this DSAS-type uncertainty at every rolling origin.
  * Forward comparison relative to 2025: Pearson r of the change, direction agreement
    (|change| <= 10 m unassigned) and potential erosion / accretion areas by zone.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import rolling_origin as L
import uncertainty as U
import zones as ZM

EP = L.EPOCHS
DATES = EP + 0.1178                       # DSAS shoreline dates (12 February of each year)
DSAS_T = {2030: 2030.9, 2035: 2035.9, 2045: 2045.9}   # DSAS 6.1 forecast dates (set from the run date)
H_OF = {2030: 5, 2035: 10, 2045: 20}
CB, CO, CA, GR = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"


def _lrr_stats(t, y):
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    n = len(t)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan, n
    b, a = np.polyfit(t, y, 1)
    res = y - (a + b * t)
    lse = np.sqrt((res ** 2).sum() / (n - 2))
    se_b = lse / np.sqrt(((t - t.mean()) ** 2).sum())
    lci90 = stats.t.ppf(0.95, n - 2) * se_b
    return a, b, lse, lci90, n


# ------------------------------------------------------------------------------------------------
# 1. Zone evidence
# ------------------------------------------------------------------------------------------------
def zone_table(master):
    z = ZM.assign(master["transorder"])
    lrr, ci = master["lrr_1990_2025"], master["lci90_1990_2025"]
    try:
        from pyproj import Transformer
        T = Transformer.from_crs(32646, 4326, always_xy=True)
        lon, lat = T.transform(master["x0_base"].to_numpy(), master["y0_base"].to_numpy())
    except Exception:
        lat = np.full(len(master), np.nan)
    rows = []
    for (zid, rng, admin, setting), name in zip(ZM.EVIDENCE, ZM.NAMES):
        m = np.asarray(z == name)
        rows.append({"Zone": zid, "Transects": rng, "n": int(m.sum()), "Length (km)": round(m.sum() * 0.05, 1),
                     "Latitude (°N)": f"{np.nanmax(lat[m]):.3f}–{np.nanmin(lat[m]):.3f}",
                     "Administrative unit": admin, "Coastal setting / land use": setting,
                     "Median LRR (m/yr) [IQR]": f"{np.nanmedian(lrr[m]):.1f} [{np.nanpercentile(lrr[m], 25):.1f}, {np.nanpercentile(lrr[m], 75):.1f}]",
                     "Significant erosion (%)": round(100 * np.nanmean((lrr[m] + ci[m]) < 0), 1),
                     "Significant accretion (%)": round(100 * np.nanmean((lrr[m] - ci[m]) > 0), 1)})
    groups = [lrr[np.asarray(z == n)].dropna() for n in ZM.NAMES]
    H, p = stats.kruskal(*groups)
    return pd.DataFrame(rows), H, p


# ------------------------------------------------------------------------------------------------
# 2. Alongshore dependence of hindcast errors (basis of the 4-km bootstrap block, Fig. S2)
# ------------------------------------------------------------------------------------------------
def error_acf(store, methods, max_lag=200):
    rows = []
    for H in (5, 10, 20):
        s = store[(H, 2025 - H)]
        for m in methods:
            if m not in s["preds"]:
                continue
            e = s["y"] - s["preds"][m]
            e = e - np.nanmean(e)
            order = np.argsort(s["transorder"])
            e = e[order]
            v = np.nanvar(e)
            acf = [1.0] + [np.nanmean(e[:-k] * e[k:]) / v for k in range(1, max_lag + 1)]
            acf = np.array(acf)
            first = lambda thr: (int(np.argmax(acf < thr)) if np.any(acf < thr) else np.nan)
            lag_e, lag_02 = first(np.exp(-1)), first(0.2)
            rows.append({"Horizon (yr)": H, "Method": m, "e-folding lag (transects)": lag_e, "e-folding distance (km)": lag_e * 0.05,
                         "Lag with ACF < 0.2 (km)": lag_02 * 0.05, "acf": acf})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# 3. Emulating DSAS 6.1 forecasts (position and uncertainty) from the LRR statistics
# ------------------------------------------------------------------------------------------------
def dsas_emulation(master, D):
    rows, k = [], {}
    st = np.array([_lrr_stats(DATES, D[i]) for i in range(len(D))])
    a, b, lse, lci, n = st.T
    for yr, T in DSAS_T.items():
        pos = a + b * T
        dsas = master[f"arcgis_signed_dist_{yr}"].to_numpy()
        unc = master[f"arcgis_unc_{yr}"].to_numpy()
        h = T - DATES[-1]
        base = np.sqrt(lse ** 2 + (lci * h) ** 2)
        ok = ~np.isnan(pos) & ~np.isnan(dsas) & ~np.isnan(base) & ~np.isnan(unc)
        k[yr] = float(np.median(unc[ok] / base[ok]))
        rows.append({"Target year": yr, "DSAS forecast date": T, "Transects": int(ok.sum()),
                     "Position: r": round(np.corrcoef(pos[ok], dsas[ok])[0, 1], 3),
                     "Position: median |diff| (m)": round(np.median(np.abs(pos[ok] - dsas[ok])), 1),
                     "Uncertainty: r": round(np.corrcoef(base[ok], unc[ok])[0, 1], 3),
                     "Uncertainty factor k": round(k[yr], 2),
                     "DSAS seaward of −150 m limit (%)": round(100 * np.nanmean(dsas > L.CENSOR), 1)})
    return pd.DataFrame(rows), k


def dsas_hindcast_coverage(D, store, k_by_h):
    """Coverage of the DSAS-type uncertainty (k*sqrt(LSE^2+(LCI90*h)^2), from shorelines <= origin) out of time."""
    rows = []
    for (H, origin), s in sorted(store.items()):
        ko = L.year_to_k(origin)
        tr = s["transorder"]
        idx = np.asarray(tr) - 1
        st = np.array([_lrr_stats(DATES[:ko + 1], D[i, :ko + 1]) for i in idx])
        a, b, lse, lci, n = st.T
        Uh = k_by_h[H] * np.sqrt(lse ** 2 + (lci * H) ** 2)
        pred = s["preds"]["LRR (OLS, DSAS-type)"]
        y = s["y"]
        ok = ~np.isnan(Uh) & ~np.isnan(y) & ~np.isnan(pred)
        rows.append({"Horizon (yr)": H, "Origin": origin, "Target": origin + H, "Fold": "held-out" if origin + H == 2025 else "development",
                     "Transects": int(ok.sum()), "Coverage of DSAS-type ±U (%)": round(100 * np.mean(np.abs(y[ok] - pred[ok]) <= Uh[ok]), 1),
                     "Median U (m)": round(np.median(Uh[ok]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# 4. Forward comparison ML vs DSAS 6.1
# ------------------------------------------------------------------------------------------------
def classify(x, tol=10.0):
    return np.where(x < -tol, -1, np.where(x > tol, 1, 0))


def forward_comparison(master, fc, Q):
    d25 = master["dist_2025"].to_numpy()
    z = np.asarray(ZM.assign(master["transorder"]).astype(str))
    agree, zone_rows, area_rows = [], [], []
    for yr in (2030, 2035, 2045):
        H = H_OF[yr]
        dsas = master[f"arcgis_signed_dist_{yr}"].to_numpy()
        variants = {"DSAS 6.1 (as delivered)": dsas - d25,
                    "DSAS 6.1 (bounded at −150 m)": np.minimum(dsas, L.CENSOR) - d25,
                    "LRR (DSAS-type)": fc[H]["LRR (OLS, DSAS-type)"] - d25,
                    "ML ensemble": fc[H][U.ml_key(H)] - d25}
        if H == 10:
            variants["ML ensemble (direct 10-yr)"] = fc[10][U.ml_key(10, True)] - d25
        cD = classify(variants["DSAS 6.1 (bounded at −150 m)"])
        for ml in [k for k in variants if k.startswith("ML")]:
            cM = classify(variants[ml])
            ok = ~np.isnan(variants[ml]) & ~np.isnan(dsas)
            a, bb = variants["DSAS 6.1 (bounded at −150 m)"][ok], variants[ml][ok]
            agree.append({"Target year": yr, "ML forecast": ml, "Transects": int(ok.sum()),
                          "Pearson r (change)": round(np.corrcoef(a, bb)[0, 1], 2),
                          "Both erosion (%)": round(100 * np.mean((cD[ok] == -1) & (cM[ok] == -1)), 1),
                          "Both accretion (%)": round(100 * np.mean((cD[ok] == 1) & (cM[ok] == 1)), 1),
                          "DSAS accretion, ML erosion (%)": round(100 * np.mean((cD[ok] == 1) & (cM[ok] == -1)), 1),
                          "DSAS erosion, ML accretion (%)": round(100 * np.mean((cD[ok] == -1) & (cM[ok] == 1)), 1),
                          "Either within ±10 m (%)": round(100 * np.mean((cD[ok] == 0) | (cM[ok] == 0)), 1),
                          "Mean difference ML − DSAS (m)": round(float(np.mean(bb - a))),
                          "Median |difference| (m)": round(float(np.median(np.abs(bb - a))))})
        for name, v in variants.items():
            for zn, zs in list(zip(ZM.NAMES, ZM.SHORT)) + [(None, "Coast-wide")]:
                m = np.ones(len(v), bool) if zn is None else (z == zn)
                m = m & ~np.isnan(v)
                area_rows.append({"Target year": yr, "Method": name, "Zone": zs,
                                  "Mean change (m)": round(float(np.mean(v[m]))),
                                  "Erosion area (ha)": round(float(np.sum(np.maximum(0, -v[m])) * L.TRANSECT_SPACING / 1e4)),
                                  "Accretion area (ha)": round(float(np.sum(np.maximum(0, v[m])) * L.TRANSECT_SPACING / 1e4)),
                                  "Net land change (ha)": round(float(np.sum(v[m]) * L.TRANSECT_SPACING / 1e4))})
        # uncertainty comparison
        unc = master[f"arcgis_unc_{yr}"].to_numpy()
        q = Q[("ML ensemble", yr)]
        hw_ml = (q["P95"] - q["P05"]) / 2
        ql = Q[("LRR (DSAS-type)", yr)]
        hw_l = (ql["P95"] - ql["P05"]) / 2
        zone_rows.append({"Target year": yr, "DSAS 6.1 reported ±U, median (m)": round(np.nanmedian(unc)),
                          "LRR empirical 90% PI half-width, median (m)": round(np.nanmedian(hw_l)),
                          "ML ensemble empirical 90% PI half-width, median (m)": round(np.nanmedian(hw_ml))})
    return pd.DataFrame(agree), pd.DataFrame(area_rows), pd.DataFrame(zone_rows), variants


# ------------------------------------------------------------------------------------------------
# 5. Figures
# ------------------------------------------------------------------------------------------------
def fig_alongshore(master, fc):
    d25 = master["dist_2025"].to_numpy()
    t = master["transorder"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True)
    for ax, yr, lab in zip(axes, (2030, 2035, 2045), "abc"):
        H = H_OF[yr]
        dsas = np.minimum(master[f"arcgis_signed_dist_{yr}"].to_numpy(), L.CENSOR) - d25
        raw = master[f"arcgis_signed_dist_{yr}"].to_numpy() - d25
        ml = fc[H][U.ml_key(H)] - d25
        sm = lambda x: pd.Series(x).rolling(9, center=True, min_periods=3).mean().to_numpy()
        disagree = (classify(dsas) * classify(ml)) < 0
        for i in np.where(disagree)[0]:
            ax.axvspan(t[i] - 0.5, t[i] + 0.5, color="#d9d9d9", lw=0, zorder=0)
        ax.plot(t, sm(raw), color=CA, lw=0.8, ls=":", label="DSAS 6.1 (as delivered, beyond −150 m limit)")
        ax.plot(t, sm(dsas), color=CA, lw=1.6, label="DSAS 6.1 Kalman-filter forecast (bounded)")
        ax.plot(t, sm(ml), color=CO, lw=1.6, label="ML ensemble forecast")
        ax.axhline(0, color="k", lw=0.7)
        for b in ZM.PLOT_BREAKS:
            ax.axvline(b, color=GR, lw=0.7, ls="--")
        ax.set_ylabel(f"Change 2025→{yr} (m)")
        ax.set_title(f"({lab}) {H}-year forecast ({yr})", loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(-900, 1100)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if lab == "a":
            for x, zs in zip([137, 512, 906, 1263], ZM.SHORT):
                ax.text(x, 1020, zs, ha="center", fontsize=8, color="#444")
            ax.legend(loc="lower left", fontsize=7.8, frameon=False, ncol=3)
    axes[-1].set_xlabel("Transect number (north → south, 50 m spacing); grey bars: opposite direction of change (|Δ| > 10 m)")
    fig.tight_layout()
    return fig


def fig_scatter_area(variants_by_year, area, hind, cov, agree):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    ax = axes[0]
    for yr, col in zip((2030, 2035, 2045), ("#9cc3ef", "#2a78d6", "#0f3f80")):
        v = variants_by_year[yr]
        a, b = v["DSAS 6.1 (bounded at −150 m)"], v["ML ensemble"]
        ok = ~np.isnan(a) & ~np.isnan(b)
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        ax.scatter(a[ok], b[ok], s=3, alpha=0.35, color=col, label=f"{yr} (r = {r:.2f})", rasterized=True)
    ax.plot([-1500, 1000], [-1500, 1000], color="k", lw=0.8, ls="--")
    ax.axhline(0, color=GR, lw=0.6); ax.axvline(0, color=GR, lw=0.6)
    ax.set_xlim(-1500, 1000); ax.set_ylim(-1500, 1000)
    ax.set_xlabel("DSAS 6.1 forecast change (m)"); ax.set_ylabel("ML ensemble forecast change (m)")
    ax.set_title("(a) Transect-level agreement", loc="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, markerscale=3, loc="lower right")

    ax = axes[1]
    cw = area[area.Zone == "Coast-wide"]
    meths = ["DSAS 6.1 (bounded at −150 m)", "LRR (DSAS-type)", "ML ensemble"]
    cols = [CA, CB, CO]
    w = 0.26
    for j, (mth, col) in enumerate(zip(meths, cols)):
        g = cw[cw.Method == mth].set_index("Target year")
        x = np.arange(3) + (j - 1) * w
        ax.bar(x, -g["Erosion area (ha)"], w, color=col, alpha=0.9, label=mth.replace(" (bounded at −150 m)", ""))
        ax.bar(x, g["Accretion area (ha)"], w, color=col, alpha=0.45)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["2030", "2035", "2045"])
    ax.set_ylabel("Potential area (ha): accretion (+) / erosion (−)")
    ax.set_title("(b) Potential erosion and accretion area", loc="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    ax = axes[2]
    hs = np.array([5, 10, 20])
    for mth, col, off, lab in [("LRR (OLS, DSAS-type)", CA, -0.6, "DSAS 6.1-type forecast (LRR emulator)"),
                               ("ML ensemble", CO, 0.6, "ML ensemble")]:
        g = hind[hind.Method == mth].set_index("Horizon_yr").loc[hs]
        ax.errorbar(hs + off, g.RMSE, yerr=[g.RMSE - g.RMSE_lo95, g.RMSE_hi95 - g.RMSE], fmt="o", color=col, capsize=3, label=lab)
    ax.set_xticks(hs); ax.set_xticklabels(["5 yr", "10 yr", "20 yr"])
    ax.set_ylabel("Out-of-time RMSE on 2025 (m), 95% CI")
    ax.set_title("(c) Hindcast accuracy on the held-out 2025 shoreline", loc="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for s in ("top", "right"):
        for a_ in axes:
            a_.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def block_sensitivity(store, blocks=(40, 80, 120)):
    rows = []
    for H in (5, 10, 20):
        s = store[(H, 2025 - H)]
        ms = ["Persistence (no change)", "LRR (OLS, DSAS-type)", U.ml_key(H)] + ([U.ml_key(10, True)] if H == 10 else [])
        for blk in blocks:
            bs = L.block_bootstrap(s["y"], {m: s["preds"][m] for m in ms}, s["transorder"], block=blk)
            for m in ms:
                r = bs[m]["rmse"]
                rows.append({"Horizon (yr)": H, "Method": m, "Block (km)": blk * 0.05,
                             "RMSE 95% CI (m)": f"{np.percentile(r, 2.5):.0f}–{np.percentile(r, 97.5):.0f}"})
    return pd.DataFrame(rows).pivot_table(index=["Horizon (yr)", "Method"], columns="Block (km)", values="RMSE 95% CI (m)", aggfunc="first").reset_index()


def run(master, D, store, fc, Q, boot, OUT, FIG):
    """Write the comparison tables to OUT and Fig. 10 (and an alongshore diagnostic) to FIG.

    boot: held-out-2025 RMSE with 95% bootstrap CIs (rolling_origin.heldout_bootstrap), for Fig. 10c.
    """
    zt, H, p = zone_table(master)
    zt.to_csv(f"{OUT}/Table_S5_zone_delineation.csv", index=False)
    acf = error_acf(store, ["LRR (OLS, DSAS-type)", U.ml_key(5), U.ml_key(10), "Persistence (no change)"])
    acf.drop(columns="acf").to_csv(f"{OUT}/FigS2_error_autocorrelation_summary.csv", index=False)
    block_sensitivity(store).to_csv(f"{OUT}/bootstrap_block_length_sensitivity.csv", index=False)
    emu, k = dsas_emulation(master, D)
    emu.to_csv(f"{OUT}/Table_S6_DSAS61_emulator_fidelity.csv", index=False)
    k_by_h = {H_OF[y]: v for y, v in k.items()}
    cov = dsas_hindcast_coverage(D, store, k_by_h)
    cov.to_csv(f"{OUT}/DSAS_type_uncertainty_coverage_hindcast.csv", index=False)
    variants_by_year = {}
    agree, area, unc, _ = forward_comparison(master, fc, Q)
    agree.to_csv(f"{OUT}/ML_vs_DSAS61_direction_agreement.csv", index=False)
    area.to_csv(f"{OUT}/ML_vs_DSAS61_zone_change_and_area.csv", index=False)
    unc.to_csv(f"{OUT}/uncertainty_width_comparison.csv", index=False)
    d25 = master["dist_2025"].to_numpy()
    for yr in (2030, 2035, 2045):
        Hh = H_OF[yr]
        variants_by_year[yr] = {"DSAS 6.1 (bounded at −150 m)": np.minimum(master[f"arcgis_signed_dist_{yr}"].to_numpy(), L.CENSOR) - d25,
                                "ML ensemble": fc[Hh][U.ml_key(Hh)] - d25}
    hind = boot[boot.Method.isin(["LRR (OLS, DSAS-type)", U.ml_key(5), U.ml_key(10), U.ml_key(20)])].copy()
    hind.loc[hind.Method.str.startswith("ML ensemble"), "Method"] = "ML ensemble"
    hind = hind.drop_duplicates(["Horizon_yr", "Method"], keep="first")
    f1 = fig_alongshore(master, fc)
    f2 = fig_scatter_area(variants_by_year, area, hind, cov, agree)
    for f, nm in [(f1, "ML_vs_DSAS61_alongshore_diagnostic"), (f2, "Fig10_ML_vs_DSAS61")]:
        f.savefig(f"{FIG}/{nm}.png", dpi=300, bbox_inches="tight")
        f.savefig(f"{FIG}/{nm}.pdf", bbox_inches="tight")
    return dict(zone=zt, kruskal=(H, p), acf=acf, emu=emu, k=k, cov=cov, agree=agree, area=area, unc=unc, hind=hind)


# ------------------------------------------------------------------------------------------------
# 6. Supplementary figures: zone delineation map and alongshore error autocorrelation
# ------------------------------------------------------------------------------------------------
YARDS = [(22.4013, 91.7458), (22.4247, 91.7453), (22.4432, 91.7314), (22.4482, 91.7233), (22.4506, 91.7298),
         (22.4616, 91.7286), (22.4668, 91.7232), (22.4747, 91.7173), (22.4808, 91.7139), (22.5058, 91.6985),
         (22.5136, 91.6949), (22.5178, 91.6876)]   # OpenStreetMap ship-breaking / ship-recycling yards (2026)


def fig_zone_map(master):
    from pyproj import Transformer
    T = Transformer.from_crs(32646, 4326, always_xy=True)
    d25 = master["dist_2025"].to_numpy()
    x = master["x0_base"] - d25 * master["ux"]
    y = master["y0_base"] - d25 * master["uy"]
    lon, lat = T.transform(x.to_numpy(), y.to_numpy())
    z = np.asarray(ZM.assign(master["transorder"]).astype(str))
    cols = ["#2a78d6", "#1baf7a", "#eb6834", "#7a4fb3"]
    fig, ax = plt.subplots(figsize=(5.2, 6.4))
    for name, c, s in zip(ZM.NAMES, cols, ZM.SHORT):
        m = z == name
        ax.scatter(lon[m], lat[m], s=2, color=c, label=name)
    ya, xa = zip(*YARDS)
    ax.scatter(xa, ya, marker="^", s=22, color="k", label="Ship-breaking yards (OpenStreetMap)")
    for b, txt in zip(ZM.BREAKS, ["Mirsharai | Sitakunda boundary", "Northernmost ship-breaking yard (Kumira)",
                                  "Sitakunda | Chattogram City boundary"]):
        i = b - 1
        ax.annotate(txt, (lon[i], lat[i]), xytext=(lon[i] + 0.06, lat[i] + 0.01), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad(22.5)))
    leg = ax.legend(fontsize=7, frameon=False, loc="lower left")
    for h in leg.legend_handles:
        h.set_sizes([18])
    ax.set_xlim(91.38, 92.05)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_acf(acf):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, H, lab in zip(axes, (5, 10, 20), "abc"):
        for _, r in acf[acf["Horizon (yr)"] == H].iterrows():
            nm = r.Method.replace("ML ensemble (equal-weight mean) ", "ML ensemble ").replace("(OLS, DSAS-type)", "(DSAS-type)")
            ax.plot(np.arange(len(r.acf)) * 0.05, r.acf, lw=1.4, label=nm)
        ax.axhline(np.exp(-1), color="k", lw=0.7, ls="--")
        ax.axvline(4, color=GR, lw=1, ls=":")
        ax.set_title(f"({lab}) {H}-year hindcast (target 2025)", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Alongshore lag (km)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Autocorrelation of forecast error")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    return fig


def run_supp_figs(master, acf, FIG):
    for f, nm in [(fig_zone_map(master), "FigS3_zone_delineation_map"), (fig_acf(acf), "FigS2_error_autocorrelation")]:
        f.savefig(f"{FIG}/{nm}.png", dpi=300, bbox_inches="tight")
        f.savefig(f"{FIG}/{nm}.pdf", bbox_inches="tight")
