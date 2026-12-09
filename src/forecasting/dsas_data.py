"""Load the DSAS 6.1 outputs into one table with one row per transect (1,464 transects).

Columns of the returned table
  transorder, baselineid, groupid, azimuth, tcd     transect identifiers and chainage (TCD, m)
  x0_base, y0_base, ux, uy                          transect origin on the baseline and unit vector (EPSG:32646)
  dist_1990 ... dist_2025                           DSAS distance of each shoreline from the baseline (m);
                                                    more negative = more landward; bounded at -150 m
  epr_<p>, eprunc_<p>, nsm_<p>, sce_<p>             5-year DSAS statistics, p = 1990_1995 ... 2020_2025
  <stat>_1990_2025                                  full-period DSAS statistics (shrcount, lrr, lr2, lci90, lse,
                                                    wlr, wr2, epr, nsm, sce)
  arcgis_signed_dist_<y>, arcgis_unc_<y>            DSAS 6.1 Kalman-filter forecast position (signed, m) and its
                                                    reported uncertainty (m) for y = 2030, 2035, 2045
  coastal_zone                                      zone of the transect (zones.py)

The DSAS 6.1 forecast tool reports distance as -|distance| when a forecast point lies seaward of
the baseline; the signed distance is therefore recovered by projecting the forecast point onto
the transect direction.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DSAS_DIR, DSAS_FORECAST_DIR  # noqa: E402

import zones  # noqa: E402

YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]
PERIODS = ["1990_1995", "1995_2000", "2000_2005", "2005_2010", "2010_2015", "2015_2020", "2020_2025"]
N_TRANSECTS = 1464

FULL_RUN = DSAS_DIR / "1990-2025" / "DSAS_TEMP_10914398246847193945"
FORECAST_POINTS = {
    2030: DSAS_FORECAST_DIR / "5" / "DSAS_TEMP_18030523364163571466" / "transects_20261108_125403_forecast_points.csv",
    2035: DSAS_FORECAST_DIR / "10" / "DSAS_TEMP_13712154571607463011" / "transects_20261108_125403_forecast_points.csv",
    2045: DSAS_FORECAST_DIR / "20" / "DSAS_TEMP_9822009621060984062" / "transects_20261108_125403_forecast_points.csv",
}


def _transect_geometry():
    """Origin (first vertex on the baseline) and unit direction of every transect."""
    with open(FULL_RUN / "Transects.geojson") as f:
        features = json.load(f)["features"]
    rows = []
    for feat in features:
        p0, p1 = (np.array(c, dtype=float) for c in (feat["geometry"]["coordinates"][0],
                                                       feat["geometry"]["coordinates"][-1]))
        vec = p1 - p0
        norm = np.linalg.norm(vec)
        u = vec / norm if norm > 0 else np.zeros(2)
        rows.append({"transorder": int(feat["properties"]["transorder"]),
                     "x0_base": p0[0], "y0_base": p0[1], "ux": u[0], "uy": u[1]})
    return pd.DataFrame(rows).sort_values("transorder").drop_duplicates("transorder")


def load_dsas_data():
    """Merge the DSAS 6.1 intersect, rate and forecast tables on `transorder`."""
    full_int = pd.read_csv(FULL_RUN / "transects_intersect_20261108_122954.csv")
    full_rat = pd.read_csv(FULL_RUN / "transects_rates_20261108_122954.csv")
    geom = _transect_geometry()

    # shoreline distances 1990 ... 2025 (one column per shoreline year)
    full_int["year"] = pd.to_datetime(full_int["shoreline0"], format="%m/%d/%Y").dt.year
    dist = full_int.pivot(index="transorder", columns="year", values="distance").reindex(range(1, N_TRANSECTS + 1))
    dist.columns = [f"dist_{y}" for y in dist.columns]

    master = full_rat[["transorder", "baselineid", "groupid", "azimuth", "tcd"]].copy()
    master = master.merge(geom, on="transorder", how="left")
    master = master.merge(dist.reset_index(), on="transorder", how="left")

    # 5-year DSAS statistics
    for p in PERIODS:
        r = pd.read_csv(DSAS_DIR / "CSV" / f"{p}_transects_rates.csv")
        r = r[["transorder", "epr", "eprunc", "nsm", "sce"]].rename(
            columns={c: f"{c}_{p}" for c in ("epr", "eprunc", "nsm", "sce")})
        master = master.merge(r, on="transorder", how="left")

    # full-period DSAS statistics
    cols = ["shrcount", "lrr", "lr2", "lci90", "lse", "wlr", "wr2", "epr", "nsm", "sce"]
    master = master.merge(full_rat[["transorder"] + cols].rename(columns={c: f"{c}_1990_2025" for c in cols}),
                          on="transorder", how="left")

    # DSAS 6.1 Kalman-filter forecasts
    for year, path in FORECAST_POINTS.items():
        fc = pd.read_csv(path).merge(geom, on="transorder", how="left")
        proj_u = (fc["intersectx"] - fc["x0_base"]) * fc["ux"] + (fc["intersecty"] - fc["y0_base"]) * fc["uy"]
        fc[f"arcgis_raw_dist_{year}"] = fc["distance"]
        fc[f"arcgis_signed_dist_{year}"] = -proj_u        # same sign convention as the historical distances
        fc[f"arcgis_unc_{year}"] = fc["uncertain0"].abs()
        fc[f"arcgis_x_{year}"] = fc["intersectx"]
        fc[f"arcgis_y_{year}"] = fc["intersecty"]
        keep = ["transorder"] + [f"arcgis_{k}_{year}" for k in ("raw_dist", "signed_dist", "unc", "x", "y")]
        master = master.merge(fc[keep], on="transorder", how="left")

    master["coastal_zone"] = zones.assign(master["transorder"])
    return master.sort_values("transorder").reset_index(drop=True)
