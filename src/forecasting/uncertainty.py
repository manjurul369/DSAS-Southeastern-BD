"""
Empirical prediction intervals and probability of retreat (manuscript Section 3.6, Eqs. 20-21).

For a method m and horizon H, the out-of-time errors e = observed - forecast are pooled over the
rolling-origin folds. The predictive distribution of a 2030/2035/2045 position is

    position_i(tau) = forecast_i + Q_tau(e),   bounded at the -150 m transect-origin limit,

the 5th-95th and 25th-75th percentiles give the 90% and 50% prediction intervals, and
P(retreat > 100 m) is the share of pooled errors for which the projected change from 2025 is
below -100 m.
"""
import numpy as np

import rolling_origin as L

QS = [0.05, 0.25, 0.50, 0.75, 0.95]
HZ = {5: 2030, 10: 2035, 20: 2045}
LRR = "LRR (OLS, DSAS-type)"
KAL = "Kalman filter"


def ml_key(H, direct=False):
    if direct:
        return "ML ensemble (equal-weight mean) [direct 10-yr]"
    return "ML ensemble (equal-weight mean) [5-yr]" if H == 5 else "ML ensemble (equal-weight mean) [recursive 5-yr]"


def residuals(store, method, H):
    """obs - pred, pooled over every out-of-time fold (development + held-out 2025) for this horizon."""
    e = [s["y"] - s["preds"][method] for (h, o), s in store.items() if h == H and method in s["preds"]]
    return np.sort(np.concatenate(e))


def predictive_quantiles(pred, e_sorted):
    q = np.quantile(e_sorted, QS)
    out = {f"P{int(100 * qq):02d}": np.minimum(pred + qv, L.CENSOR) for qq, qv in zip(QS, q)}
    out["point"] = pred
    return out


def prob_retreat(pred, d2025, e_sorted, thr=100.0):
    """P(d_future - d2025 < -thr) using the empirical error distribution."""
    t = d2025 - thr - pred
    return np.searchsorted(e_sorted, t, side="left") / len(e_sorted)


def build(master, D, store, fc):
    """Returns tidy per-transect forecast quantiles for the methods shown in the figures."""
    d25 = master["dist_2025"].to_numpy()
    rows = {}
    for H, yr in HZ.items():
        for lab, m in [("LRR (DSAS-type)", LRR), ("ML ensemble", ml_key(H)), ("Kalman", KAL)] + (
                [("ML ensemble direct-10", ml_key(10, True))] if H == 10 else []):
            e = residuals(store, m, H)
            pq = predictive_quantiles(fc[H][m], e)
            pq["P_retreat_gt100"] = prob_retreat(fc[H][m], d25, e)
            pq["P_advance_gt100"] = 1 - np.searchsorted(e, d25 + 100 - fc[H][m], side="right") / len(e)
            rows[(lab, yr)] = pq
    return rows
