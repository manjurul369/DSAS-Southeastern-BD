"""
Spatial-block cross-validation on the 2025 shoreline (protocol comparison, Table S8).

This protocol is shown only to demonstrate how it inflates apparent accuracy. Training and test
targets are both the 2025 shoreline, and the folds are blocks of 5 neighbouring transects
(GroupKFold, 5 folds), so the score measures spatial interpolation of the 2025 shoreline rather
than forecasting skill. Inputs are the shorelines up to 2020, 2015 or 2005 (horizons 5, 10, 20 yr).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ALL_YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]
BASELINE_COLS = ["pred_epr", "pred_lrr", "pred_wlr", "pred_theilsen", "pred_kalman", "pred_damped"]


def evaluate_predictions(y_true, y_pred, clip_buffer=True):
    """
    MAE, RMSE and R2 of shoreline-distance predictions (m); predictions are bounded at the -150 m
    transect-origin limit when clip_buffer is True.
    """
    y_p = np.minimum(y_pred, -150.0) if clip_buffer else np.asarray(y_pred, dtype=float)
    y_t = np.asarray(y_true, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "y_pred": y_p}


def build_strictly_causal_features(master_df, cutoff_year, horizon=5, include_spatial_context=False):
    """
    Predictors of the spatial-block cross-validation, computed from shorelines at years <= cutoff_year.

    Each transect's predictors depend only on its own record up to cutoff_year and on static geometry
    (include_spatial_context=False), so no information from neighbouring transects enters.
    """
    avail_years = [y for y in ALL_YEARS if y <= cutoff_year]
    dist_cols = [f"dist_{y}" for y in avail_years]
    sub = master_df[dist_cols].copy()
    sub.columns = avail_years
    t_arr = np.array(avail_years, dtype=float)
    n = len(sub)

    lrr_slope = np.full(n, np.nan)
    lrr_proj = np.full(n, np.nan)
    lr2_val = np.full(n, np.nan)
    wlr_slope = np.full(n, np.nan)
    theilsen_slope = np.full(n, np.nan)
    kalman_pos = np.full(n, np.nan)
    kalman_vel = np.full(n, np.nan)
    ema_pos = np.full(n, np.nan)
    med3_pos = np.full(n, np.nan)
    q25_pos = np.full(n, np.nan)

    for i in range(n):
        row = sub.iloc[i].values.astype(float)
        mask = ~np.isnan(row)
        if mask.sum() < 2:
            continue
        tv = t_arr[mask]
        yv = row[mask]

        # 1. Ordinary Least Squares Linear Regression Rate (LRR <= cutoff_year)
        slope, intercept = np.polyfit(tv, yv, 1)
        lrr_slope[i] = slope
        lrr_proj[i] = intercept + slope * (cutoff_year + horizon)
        y_hat = intercept + slope * tv
        ss_res = np.sum((yv - y_hat) ** 2)
        ss_tot = np.sum((yv - np.mean(yv)) ** 2)
        lr2_val[i] = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0

        # 2. Recency-Weighted Linear Regression (WLR <= cutoff_year)
        w = np.linspace(1.0, 3.0, len(tv)) ** 2
        w_slope, _ = np.polyfit(tv, yv, 1, w=w)
        wlr_slope[i] = w_slope

        # 3. Robust Theil-Sen Median Slope (<= cutoff_year)
        pair_slopes = []
        for a in range(len(tv)):
            for b in range(a + 1, len(tv)):
                pair_slopes.append((yv[b] - yv[a]) / (tv[b] - tv[a]))
        theilsen_slope[i] = np.median(pair_slopes)

        # 4. Causal Exponential Moving Average & 3-Point Median (<= cutoff_year)
        ema = yv[0]
        for val in yv[1:]:
            ema = 0.60 * val + 0.40 * ema
        ema_pos[i] = ema
        med3_pos[i] = np.median(yv[-3:])
        q25_pos[i] = np.percentile(yv[-3:], 25)

        # 5. 1D State-Space Kalman Filter (<= cutoff_year)
        x_est = yv[0]
        v_est = slope
        P = np.array([[100.0, 0.0], [0.0, 10.0]])
        Q = np.array([[25.0, 0.0], [0.0, 0.5]])
        R = 100.0
        for idx_k in range(1, len(tv)):
            dt = tv[idx_k] - tv[idx_k - 1]
            F = np.array([[1.0, dt], [0.0, 1.0]])
            x_pred = x_est + v_est * dt
            v_pred = v_est
            P = F @ P @ F.T + Q
            y_res = yv[idx_k] - x_pred
            S = P[0, 0] + R
            K = P[:, 0] / S
            x_est = x_pred + K[0] * y_res
            v_est = v_pred + K[1] * y_res
            P = (np.eye(2) - np.outer(K, [1.0, 0.0])) @ P
        kalman_pos[i] = x_est
        kalman_vel[i] = v_est

    d_t = sub[cutoff_year]
    d_tm5 = sub[cutoff_year - 5] if (cutoff_year - 5) in sub.columns else d_t
    d_tm10 = sub[cutoff_year - 10] if (cutoff_year - 10) in sub.columns else d_tm5
    d_tm15 = sub[cutoff_year - 15] if (cutoff_year - 15) in sub.columns else d_tm10

    df = pd.DataFrame(index=master_df.index)
    df["transorder"] = master_df["transorder"]

    # Static Geometry
    df["tcd_norm"] = master_df["tcd"] / 73150.0
    az_rad = np.deg2rad(master_df["azimuth"])
    df["sin_az"] = np.sin(az_rad)
    df["cos_az"] = np.cos(az_rad)
    df["d_az"] = master_df["azimuth"].diff().fillna(0.0)

    # Time-Shift-Invariant Relative Lag Features (strictly <= cutoff_year)
    df["d_t"] = d_t
    df["d_tm5"] = d_tm5
    df["d_tm10"] = d_tm10
    df["d_tm15"] = d_tm15
    df["ema_pos"] = ema_pos
    df["med3_pos"] = med3_pos
    df["q25_pos"] = q25_pos
    df["lrr_slope"] = lrr_slope
    df["lr2"] = lr2_val
    df["wlr_slope"] = wlr_slope
    df["theilsen_slope"] = theilsen_slope
    df["kalman_pos"] = kalman_pos
    df["kalman_vel"] = kalman_vel
    df["v_5yr"] = (d_t - d_tm5) / 5.0
    df["v_10yr"] = (d_t - d_tm10) / 10.0
    df["v_15yr"] = (d_t - d_tm15) / 15.0
    df["accel_5yr"] = (df["v_5yr"] - (d_tm5 - d_tm10) / 5.0) / 5.0
    df["d_minus_ema"] = d_t - ema_pos
    df["d_minus_med3"] = d_t - med3_pos
    df["d_minus_q25"] = d_t - q25_pos
    df["hist_std"] = sub.std(axis=1)
    df["hist_sce"] = sub.max(axis=1) - sub.min(axis=1)
    df["dist_from_buffer"] = d_t - (-150.0)
    df["horizon"] = float(horizon)

    # Statistical/State-Space Baselines (strictly <= cutoff_year)
    df["pred_epr"] = d_t + horizon * df["v_5yr"]
    df["pred_lrr"] = lrr_proj
    df["pred_wlr"] = d_t + horizon * wlr_slope
    df["pred_theilsen"] = d_t + horizon * theilsen_slope
    df["pred_kalman"] = kalman_pos + horizon * kalman_vel
    df["pred_damped"] = 0.65 * d_t + 0.35 * ema_pos + (0.30 * horizon) * df["lr2"] * theilsen_slope

    if include_spatial_context:
        for win in [5, 11, 21]:
            df[f"sp_med_d_{win}"] = d_t.rolling(win, center=True, min_periods=1).median() - d_t
            df[f"sp_std_d_{win}"] = d_t.rolling(win, center=True, min_periods=1).std().fillna(0.0)
            df[f"sp_mean_ts_{win}"] = df["theilsen_slope"].rolling(win, center=True, min_periods=1).mean()

    return df


def models():
    import lightgbm as lgb
    import xgboost as xgb
    return {
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=250, max_depth=8, min_samples_leaf=8,
                                                              l2_regularization=1.0, random_state=42),
        "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.85,
                                    colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, max_depth=6, num_leaves=31, learning_rate=0.05, subsample=0.85,
                                      colsample_bytree=0.85, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=-1),
    }


def spatial_block_cv(master):
    """5-fold spatial-block CV scores (MAE, RMSE, R2) on the 2025 shoreline for H = 5, 10, 20 yr."""
    rows = []
    for h_yr, cut_yr in [(5, 2020), (10, 2015), (20, 2005)]:
        df_c = build_strictly_causal_features(master, cutoff_year=cut_yr, horizon=h_yr, include_spatial_context=False)
        df_c["target_2025"] = master["dist_2025"]
        valid = df_c.dropna(subset=["d_t", "pred_lrr", "target_2025"]).copy()
        feature_cols = [c for c in valid.columns if c not in ["transorder", "target_2025"] + BASELINE_COLS]
        X, y = valid[feature_cols], valid["target_2025"].values
        groups = (valid["transorder"].values - 1) // 5
        for name, mdl in models().items():
            pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler()), ("model", mdl)])
            oof = np.zeros(len(valid))
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups=groups):
                pipe.fit(X.iloc[tr], y[tr])
                oof[te] = pipe.predict(X.iloc[te])
            r = evaluate_predictions(y, oof, clip_buffer=True)
            rows.append({"Horizon_yr": h_yr, "Train_window": f"1990-{cut_yr}", "Model": name, "N_transects": len(valid),
                         "MAE_m": round(r["MAE"], 2), "RMSE_m": round(r["RMSE"], 2), "R2_position": round(r["R2"], 4)})
    return pd.DataFrame(rows)
