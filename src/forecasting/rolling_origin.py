"""
Leakage-free rolling-origin forecasting of DSAS shoreline positions (manuscript Section 3.5).

  * A forecast issued from origin year t0 uses only shorelines observed at years <= t0, and every
    model is trained only on (predictor, target) pairs whose target year is <= t0.
  * Origins: 2005-2020 (H = 5 yr), 2005-2015 (H = 10 yr), 2000-2005 (H = 20 yr). Folds whose target
    precedes 2025 are development folds (model selection); the 2025 shoreline is held out and
    evaluated once.
  * Eight statistical benchmarks are extrapolated from the shorelines available at the origin.
  * Seven machine-learning regressors with hyper-parameters fixed a priori predict the shoreline
    change over one step (d[t+h] - d[t]) from 19 predictors (Table S3); coordinates are excluded.
    Ten-year forecasts are produced directly and recursively; twenty-year forecasts only recursively
    (four 5-year steps), because a direct 20-year model would need training targets after the origin.
  * The equal-weight mean of the seven models is the ML ensemble (Eq. 17).
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EPOCHS = np.arange(1990, 2030, 5)          # 1990 ... 2025 (8 epochs)
STEP = 5                                   # years between epochs
CENSOR = -150.0                            # DSAS baseline buffer: distances are bounded at -150 m
TRANSECT_SPACING = 50.0                    # m, used for transect-based area estimates
SEED = 42


def year_to_k(year):
    return int((year - EPOCHS[0]) // STEP)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def distance_matrix(master):
    """n_transects x 8 matrix of DSAS distances (1990..2025), NaN where no intersection."""
    return master[[f"dist_{y}" for y in EPOCHS]].to_numpy(dtype=float)


# --------------------------------------------------------------------------------------
# Features (strictly causal: only columns 0..k of D are touched)
# --------------------------------------------------------------------------------------
def _row_slopes(W, t):
    out = np.full(W.shape[0], np.nan)
    for i in range(W.shape[0]):
        m = ~np.isnan(W[i])
        if m.sum() >= 2:
            out[i] = np.polyfit(t[m], W[i, m], 1)[0]
    return out


def build_features(D, k, master):
    """
    Features at origin epoch index k. Only D[:, :k+1] is read, so no information after
    EPOCHS[k] can enter. Features are relative to the current position (translation-invariant)
    except d_t itself and the censoring flag, both of which are known at the origin.
    """
    H = D[:, : k + 1]
    n = H.shape[0]
    nan = np.full(n, np.nan)

    def lag(j):
        return H[:, k - j] if k - j >= 0 else nan

    d_t, l1, l2, l3 = lag(0), lag(1), lag(2), lag(3)
    lo = max(0, k - 3)
    W = H[:, lo: k + 1]
    tw = (EPOCHS[0] + STEP * np.arange(lo, k + 1)).astype(float)  # valid beyond 2025 in recursion
    with np.errstate(all="ignore"):
        mean_w = np.nanmean(W, axis=1)
        std_w = np.nanstd(W, axis=1)
        range_w = np.nanmax(W, axis=1) - np.nanmin(W, axis=1)

    f = pd.DataFrame(index=master.index)
    f["d_t"] = d_t
    f["cens_t"] = np.where(np.isnan(d_t), np.nan, (d_t >= CENSOR - 0.5).astype(float))
    f["cens_l1"] = np.where(np.isnan(l1), np.nan, (l1 >= CENSOR - 0.5).astype(float))
    f["dd1"] = d_t - l1                    # last 5-yr change
    f["dd2"] = l1 - l2                     # previous 5-yr change
    f["dd3"] = l2 - l3
    f["accel"] = f["dd1"] - f["dd2"]
    f["dev_w"] = d_t - mean_w              # departure from the 15-yr (<=4 epoch) mean
    f["std_w"] = std_w
    f["range_w"] = range_w
    f["slope_w"] = _row_slopes(W, tw)
    f["nobs_w"] = (~np.isnan(W)).sum(axis=1).astype(float)

    # Alongshore context at the SAME origin year (no temporal look-ahead)
    for col in ["dd1", "dev_w"]:
        s = f[col]
        for win in (11, 41):
            f[f"sp_{col}_{win}"] = s.rolling(win, center=True, min_periods=3).median()
    f["protrusion_41"] = f["d_t"] - f["d_t"].rolling(41, center=True, min_periods=3).median()

    az = np.deg2rad(master["azimuth"].to_numpy(float))
    f["sin_az"] = np.sin(az)
    f["cos_az"] = np.cos(az)
    return f


# --------------------------------------------------------------------------------------
# Statistical / DSAS-style baselines (no training; extrapolation from history <= origin)
# --------------------------------------------------------------------------------------
def baseline_predictions(D, k, horizon):
    H = D[:, : k + 1]
    t = EPOCHS[: k + 1].astype(float)
    t_target = EPOCHS[k] + horizon
    n = H.shape[0]
    d_t = H[:, k]
    l1 = H[:, k - 1] if k >= 1 else np.full(n, np.nan)

    out = {k_: np.full(n, np.nan) for k_ in [
        "Persistence (no change)", "Historical mean position", "EPR (last interval)",
        "LRR (OLS, DSAS-type)", "Recency-weighted LR", "Theil-Sen", "Kalman filter",
        "Damped trend"]}
    out["Persistence (no change)"] = d_t.copy()
    with np.errstate(all="ignore"):
        out["Historical mean position"] = np.nanmean(H, axis=1)
    epr = d_t + horizon * (d_t - l1) / STEP
    out["EPR (last interval)"] = np.where(np.isnan(epr), d_t, epr)

    for i in range(n):
        m = ~np.isnan(H[i])
        if np.isnan(d_t[i]):
            continue
        if m.sum() < 2:
            for key in ["LRR (OLS, DSAS-type)", "Recency-weighted LR", "Theil-Sen",
                        "Kalman filter", "Damped trend"]:
                out[key][i] = d_t[i]
            continue
        tv, yv = t[m], H[i, m]
        slope, icpt = np.polyfit(tv, yv, 1)
        out["LRR (OLS, DSAS-type)"][i] = icpt + slope * t_target
        yhat = icpt + slope * tv
        ss_tot = np.sum((yv - yv.mean()) ** 2)
        lr2 = 1 - np.sum((yv - yhat) ** 2) / ss_tot if ss_tot > 1e-9 else 0.0
        w = np.linspace(1.0, 3.0, len(tv)) ** 2
        out["Recency-weighted LR"][i] = d_t[i] + horizon * np.polyfit(tv, yv, 1, w=w)[0]
        ps = [(yv[b] - yv[a]) / (tv[b] - tv[a]) for a in range(len(tv)) for b in range(a + 1, len(tv))]
        ts = np.median(ps)
        out["Theil-Sen"][i] = d_t[i] + horizon * ts
        # two-state (position, rate) Kalman filter (Long and Plant, 2012)
        x_est, v_est = yv[0], slope
        P = np.array([[100.0, 0.0], [0.0, 10.0]])
        Q = np.array([[25.0, 0.0], [0.0, 0.5]])
        R = 100.0
        for j in range(1, len(tv)):
            dt = tv[j] - tv[j - 1]
            F = np.array([[1.0, dt], [0.0, 1.0]])
            xp, vp = x_est + v_est * dt, v_est
            P = F @ P @ F.T + Q
            res = yv[j] - xp
            K = P[:, 0] / (P[0, 0] + R)
            x_est, v_est = xp + K[0] * res, vp + K[1] * res
            P = (np.eye(2) - np.outer(K, [1.0, 0.0])) @ P
        out["Kalman filter"][i] = x_est + horizon * v_est
        ema = yv[0]
        for val in yv[1:]:
            ema = 0.60 * val + 0.40 * ema
        out["Damped trend"][i] = 0.65 * d_t[i] + 0.35 * ema + 0.30 * horizon * lr2 * ts
    return {k_: np.minimum(v, CENSOR) for k_, v in out.items()}


# --------------------------------------------------------------------------------------
# Machine-learning models (hyper-parameters fixed a priori; never tuned on the 2025 target)
# --------------------------------------------------------------------------------------
def _pipe(model, scale=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("m", model))
    return Pipeline(steps)


def ml_model_factory():
    import lightgbm as lgb
    import xgboost as xgb
    return {
        "Ridge": lambda: _pipe(Ridge(alpha=10.0), scale=True),
        "Random Forest": lambda: _pipe(RandomForestRegressor(
            n_estimators=400, min_samples_leaf=10, max_features=0.5, random_state=SEED, n_jobs=-1)),
        "Extra Trees": lambda: _pipe(ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=10, max_features=0.5, random_state=SEED, n_jobs=-1)),
        "HistGradientBoosting": lambda: _pipe(HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=40, l2_regularization=1.0,
            random_state=SEED)),
        "XGBoost": lambda: _pipe(xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_lambda=5.0, random_state=SEED, n_jobs=4)),
        "LightGBM": lambda: _pipe(lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED,
            verbose=-1, n_jobs=4)),
        "MLP (64-32)": lambda: TransformedTargetRegressor(
            regressor=_pipe(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, learning_rate_init=1e-3,
                                         max_iter=2000, early_stopping=True, random_state=SEED), scale=True),
            transformer=StandardScaler()),
    }


def training_pairs(D, master, origin_k, step_k, min_k=1):
    """
    (X, y) pairs (features at k, change to k+step_k) with target epoch k+step_k <= origin_k.
    min_k=1 requires at least one lagged shoreline (1995 onwards) so that dd1 exists.
    """
    Xs, ys, ks = [], [], []
    for k in range(min_k, origin_k - step_k + 1):
        X = build_features(D, k, master)
        y = D[:, k + step_k] - D[:, k]
        ok = ~np.isnan(y) & X["d_t"].notna().to_numpy() & X["dd1"].notna().to_numpy()
        Xs.append(X[ok])
        ys.append(y[ok])
        ks.append(np.full(ok.sum(), k))
    if not Xs:
        return None, None, None
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(ks)


def fit_models(X, y, names=None):
    fac = ml_model_factory()
    names = names or list(fac)
    fitted = {}
    for nm in names:
        mdl = fac[nm]()
        mdl.fit(X, y)
        fitted[nm] = mdl
    return fitted


def recursive_forecast(models, D, master, origin_k, n_steps):
    """Roll a 5-year change model forward n_steps times from origin_k (history <= origin only)."""
    preds = {}
    for nm, mdl in models.items():
        Dsim = D[:, : origin_k + 1].copy()
        for s in range(n_steps):
            k = origin_k + s
            X = build_features(Dsim, k, master)
            nxt = np.minimum(Dsim[:, k] + mdl.predict(X), CENSOR)
            nxt[np.isnan(Dsim[:, k])] = np.nan
            Dsim = np.column_stack([Dsim, nxt])
        preds[nm] = Dsim[:, -1]
    return preds


def direct_forecast(models, D, master, origin_k):
    X = build_features(D[:, : origin_k + 1], origin_k, master)
    out = {}
    for nm, mdl in models.items():
        p = np.minimum(D[:, origin_k] + mdl.predict(X), CENSOR)
        p[np.isnan(D[:, origin_k])] = np.nan
        out[nm] = p
    return out


def add_ensemble(preds, tag):
    keys = [k for k in preds if k.endswith(tag) and not k.startswith("ML ensemble")]
    preds[f"ML ensemble (equal-weight mean){tag}"] = np.mean([preds[k] for k in keys], axis=0)
    return preds


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def metrics(y, p, persist=None):
    e = p - y
    out = {
        "MAE_m": float(np.mean(np.abs(e))),
        "RMSE_m": float(np.sqrt(np.mean(e ** 2))),
        "Bias_m": float(np.mean(e)),
        "MedAE_m": float(np.median(np.abs(e))),
        # error SD = RMSE with the coast-wide (common-mode) bias removed: spatial-pattern skill
        "ErrSD_m": float(np.std(e)),
        "R2_position": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
    }
    if persist is not None:
        mse_p = np.mean((persist - y) ** 2)
        out["Skill_vs_persistence"] = float(1 - np.mean(e ** 2) / mse_p)
        dy = y - persist
        out["R2_change"] = float(1 - np.sum((p - persist - dy) ** 2) / np.sum((dy - dy.mean()) ** 2))
    return out


BOOT_BLOCK = 80   # transects (4 km) >= e-folding distance of the alongshore error autocorrelation (2.6-3.9 km; Fig. S2)


def block_bootstrap(y, preds, transorder, block=BOOT_BLOCK, n_boot=2000, seed=SEED):
    """Alongshore block bootstrap (non-overlapping blocks of `block` transects; default 4 km) for MAE/RMSE CIs."""
    rng = np.random.default_rng(seed)
    blocks = (np.asarray(transorder) - 1) // block
    ub = np.unique(blocks)
    idx_by_b = {b: np.where(blocks == b)[0] for b in ub}
    samples = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        samples.append(np.concatenate([idx_by_b[b] for b in pick]))
    res = {}
    for nm, p in preds.items():
        e = p - y
        mae = np.array([np.mean(np.abs(e[s])) for s in samples])
        rmse = np.array([np.sqrt(np.mean(e[s] ** 2)) for s in samples])
        res[nm] = {"mae": mae, "rmse": rmse}
    return res


# Methods reported on the held-out 2025 shoreline (Fig. 7, Table S7), besides the development-selected model
HELDOUT_METHODS = {
    5: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter", "Recency-weighted LR",
        "ML ensemble (equal-weight mean) [5-yr]"],
    10: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter",
         "ML ensemble (equal-weight mean) [recursive 5-yr]", "ML ensemble (equal-weight mean) [direct 10-yr]"],
    20: ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter",
         "ML ensemble (equal-weight mean) [recursive 5-yr]"],
}
PAIR_REFERENCES = ["Persistence (no change)", "LRR (OLS, DSAS-type)", "Kalman filter"]


def heldout_bootstrap(store, sel):
    """RMSE/MAE with 95% block-bootstrap CIs on the held-out 2025 shoreline, and paired RMSE differences.

    Returns (boot, pairs): boot feeds Fig. 7 and Fig. 10c; pairs is Table S7.
    """
    boot_rows, pair_rows = [], []
    for H in (5, 10, 20):
        s = store[(H, TEST_TARGET - H)]
        dev_best = sel[sel.Horizon_yr == H].iloc[0].Method
        methods = list(dict.fromkeys(HELDOUT_METHODS[H] + [dev_best]))
        bs = block_bootstrap(s["y"], {m: s["preds"][m] for m in methods}, s["transorder"])
        for m in methods:
            e = s["preds"][m] - s["y"]
            boot_rows.append({"Horizon_yr": H, "Method": m, "Dev_selected": m == dev_best,
                              "MAE": np.mean(np.abs(e)), "MAE_lo95": np.percentile(bs[m]["mae"], 2.5),
                              "MAE_hi95": np.percentile(bs[m]["mae"], 97.5),
                              "RMSE": np.sqrt(np.mean(e ** 2)), "RMSE_lo95": np.percentile(bs[m]["rmse"], 2.5),
                              "RMSE_hi95": np.percentile(bs[m]["rmse"], 97.5)})
        for a in methods:
            for b in PAIR_REFERENCES:
                if a == b:
                    continue
                d = bs[a]["rmse"] - bs[b]["rmse"]
                rmse = lambda m: np.sqrt(np.mean((s["preds"][m] - s["y"]) ** 2))  # noqa: E731
                pair_rows.append({"Horizon_yr": H, "Method": a, "vs": b, "dRMSE_m": float(rmse(a) - rmse(b)),
                                  "dRMSE_lo95": np.percentile(d, 2.5), "dRMSE_hi95": np.percentile(d, 97.5),
                                  "P(method not better)": float(np.mean(d >= 0))})
    return pd.DataFrame(boot_rows).round(2), pd.DataFrame(pair_rows).round(3)


# --------------------------------------------------------------------------------------
# Rolling-origin evaluation
# --------------------------------------------------------------------------------------
FOLDS = {
    5: [2005, 2010, 2015, 2020],
    10: [2005, 2010, 2015],
    20: [2000, 2005],
}
TEST_TARGET = 2025


def predict_fold(D, master, origin, horizon, ml=True):
    ko = year_to_k(origin)
    preds = dict(baseline_predictions(D, ko, horizon))
    info = {}
    if ml:
        n_steps = horizon // STEP
        X, y, ks = training_pairs(D, master, ko, 1)
        if X is not None:
            mdl = fit_models(X, y)
            rec = recursive_forecast(mdl, D, master, ko, n_steps)
            tag = " [recursive 5-yr]" if n_steps > 1 else " [5-yr]"
            for nm, p in rec.items():
                preds[nm + tag] = p
            add_ensemble(preds, tag)
            info["rec_train_rows"] = len(y)
            info["rec_train_targets"] = sorted({int(EPOCHS[k + 1]) for k in ks})
        if n_steps == 2:  # a direct 10-yr model is trainable without look-ahead
            X, y, ks = training_pairs(D, master, ko, 2)
            if X is not None:
                mdl = fit_models(X, y)
                for nm, p in direct_forecast(mdl, D, master, ko).items():
                    preds[nm + " [direct 10-yr]"] = p
                add_ensemble(preds, " [direct 10-yr]")
                info["dir_train_rows"] = len(y)
                info["dir_train_targets"] = sorted({int(EPOCHS[k + 2]) for k in ks})
    return preds, info


def rolling_origin_evaluation(master, D, verbose=True):
    rows, store = [], {}
    for H, origins in FOLDS.items():
        for o in origins:
            T = o + H
            kT, ko = year_to_k(T), year_to_k(o)
            preds, info = predict_fold(D, master, o, H)
            ok = ~np.isnan(D[:, ko]) & ~np.isnan(D[:, kT])
            for p in preds.values():
                ok &= ~np.isnan(p)
            y = D[ok, kT]
            persist = preds["Persistence (no change)"][ok]
            role = "test (held out)" if T == TEST_TARGET else "development"
            for nm, p in preds.items():
                r = {"Horizon_yr": H, "Origin": o, "Target": T, "Fold_role": role, "Method": nm,
                     "Family": "Baseline" if "[" not in nm else "Machine learning", "N": int(ok.sum())}
                r.update(metrics(y, p[ok], persist))
                r.update({k_: str(v) for k_, v in info.items()})
                rows.append(r)
            store[(H, o)] = {"ok": ok, "y": y, "preds": {k_: v[ok] for k_, v in preds.items()},
                             "transorder": master["transorder"].to_numpy()[ok]}
            if verbose:
                print(f"  H={H:>2} origin={o} -> target={T} [{role}] n={ok.sum()} {info}")
    return pd.DataFrame(rows), store


def select_models(res):
    dev = res[res.Fold_role == "development"]
    sel = (dev.groupby(["Horizon_yr", "Method", "Family"]).agg(
        dev_folds=("Target", "count"), dev_mean_RMSE=("RMSE_m", "mean"), dev_mean_MAE=("MAE_m", "mean"),
        dev_mean_skill=("Skill_vs_persistence", "mean")).reset_index())
    test = res[res.Fold_role == "test (held out)"][
        ["Horizon_yr", "Method", "MAE_m", "RMSE_m", "Bias_m", "R2_position", "R2_change", "Skill_vs_persistence", "N"]]
    test = test.rename(columns={c: f"test2025_{c}" for c in test.columns if c not in ["Horizon_yr", "Method"]})
    out = sel.merge(test, on=["Horizon_yr", "Method"], how="outer")
    out["dev_rank"] = out.groupby("Horizon_yr")["dev_mean_RMSE"].rank(method="min")
    return out.sort_values(["Horizon_yr", "dev_rank"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Evaluation-protocol comparison (Table S8): training targets after the forecast origin
# --------------------------------------------------------------------------------------
def lookahead_leakage_demo(master, D, horizon, origin=None):
    """
    Trains direct H-year change models on all pairs whose target year is <= 2020 and tests them on
    origin 2025-H -> 2025. For H = 10 and 20 years the training targets (2015, 2020) lie after the
    forecast origin (look-ahead), which inflates the apparent skill.
    """
    origin = origin or TEST_TARGET - horizon
    ko, kT, s = year_to_k(origin), year_to_k(TEST_TARGET), horizon // STEP
    X, y, ks = training_pairs(D, master, year_to_k(2020), s, min_k=0)
    mdl = fit_models(X, y, names=["Random Forest", "HistGradientBoosting", "LightGBM"])
    preds = direct_forecast(mdl, D, master, ko)
    ok = ~np.isnan(D[:, ko]) & ~np.isnan(D[:, kT])
    yt = D[ok, kT]
    persist = D[ok, ko]
    rows = []
    for nm, p in preds.items():
        r = {"Horizon_yr": horizon, "Origin": origin, "Protocol": "Look-ahead: training targets up to 2020",
             "Training_target_years": str(sorted({int(EPOCHS[k + s]) for k in ks})), "Method": nm}
        r.update(metrics(yt, p[ok], persist))
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Projections from the 2025 origin (2030, 2035, 2045)
# --------------------------------------------------------------------------------------
def operational_forecasts(master, D, horizons=(5, 10, 20)):
    """Forecasts of every method from the 2025 shoreline; models are trained on all pairs up to 2025."""
    ko = year_to_k(TEST_TARGET)
    out = {}
    X5, y5, _ = training_pairs(D, master, ko, 1)
    mdl5 = fit_models(X5, y5)
    X10, y10, _ = training_pairs(D, master, ko, 2)
    mdl10 = fit_models(X10, y10)
    for H in horizons:
        preds = dict(baseline_predictions(D, ko, H))
        n_steps = H // STEP
        tag = " [recursive 5-yr]" if n_steps > 1 else " [5-yr]"
        for nm, p in recursive_forecast(mdl5, D, master, ko, n_steps).items():
            preds[nm + tag] = p
        add_ensemble(preds, tag)
        if n_steps == 2:
            for nm, p in direct_forecast(mdl10, D, master, ko).items():
                preds[nm + " [direct 10-yr]"] = p
            add_ensemble(preds, " [direct 10-yr]")
        out[H] = preds
    return out


def interval_half_width(store, method, horizon, roles=("development", "test (held out)"), q=0.90):
    """q-quantile of the absolute out-of-time errors of a method (pooled over the requested fold roles)."""
    errs = []
    for (H, o), s in store.items():
        if H != horizon or method not in s["preds"]:
            continue
        role = "test (held out)" if o + H == TEST_TARGET else "development"
        if role in roles:
            errs.append(np.abs(s["preds"][method] - s["y"]))
    if not errs:
        return np.nan
    return float(np.quantile(np.concatenate(errs), q))


def shoreline_geojson(master, dist, props):
    """LineString(s) along transect intersection points; broken where a transect has no value."""
    x = master["x0_base"].to_numpy() - dist * master["ux"].to_numpy()
    y = master["y0_base"].to_numpy() - dist * master["uy"].to_numpy()
    feats, cur = [], []
    for xi, yi in zip(x, y):
        if np.isnan(xi) or np.isnan(yi):
            if len(cur) > 1:
                feats.append(cur)
            cur = []
        else:
            cur.append([round(float(xi), 3), round(float(yi), 3)])
    if len(cur) > 1:
        feats.append(cur)
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "MultiLineString", "coordinates": feats}}
