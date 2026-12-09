# Input data

All inputs are outputs of the Digital Shoreline Analysis System, version 6.1 (DSAS 6.1; USGS),
computed from eight Landsat-derived (MNDWI) shorelines of February 1990, 1995, 2000, 2005, 2010,
2015, 2020 and 2025 along the Char Sharat–Patenga coast, Bangladesh.

* Coordinate reference system: WGS 84 / UTM zone 46N (EPSG:32646)
* 1,464 shore-normal transects (`transorder` 1–1464, north to south) at 50 m spacing
* Shoreline positional uncertainty: 10 m per shoreline (DSAS default)
* Distances are measured from the baseline along each transect and are negative; more negative
  values are more landward. A shoreline cannot be recorded closer than 150 m to the baseline, so
  distances never exceed −150 m (seaward limit); forecasts are bounded at the same value.

## `dsas/`

| Folder | Content |
|---|---|
| `1990-1995/` … `2020-2025/` | One DSAS 6.1 run per 5-year interval (two shorelines each): transects, baseline, shoreline intersections and rate statistics (EPR, EPR uncertainty, NSM, SCE), as CSV, shapefile and GeoJSON |
| `1990-2025/` | DSAS 6.1 run with all eight shorelines: intersections and rate statistics (LRR, LCI90, LSE, LR², WLR, WCI90, WR², EPR, NSM, SCE) |
| `CSV/` | Intersection and rate tables of the seven 5-year runs, one file each (same values as in the interval folders) |

Columns of the DSAS tables:

* `*_intersect.csv`: `transorder`, `baselineid`, `shoreline0` (shoreline date), `decimalye0` (decimal year),
  `distance` (m from baseline), `intersectx`, `intersecty` (m, EPSG:32646), `uncertain0` (m)
* `*_rates.csv`: `transorder`, `tcd` (alongshore chainage, m), `shrcount` (number of shorelines),
  `epr`, `eprunc` (m/yr), `nsm`, `sce` (m), and for the 1990–2025 run `lrr`, `lci90`, `lse`, `lr2`, `wlr`,
  `wci`, `wse`, `wr2`. Rate fields that cannot be computed for an interval contain 9999.99.

## `dsas_forecast/`

DSAS 6.1 Kalman-filter forecasts from the 2025 shoreline, run with the standalone DSAS 6.1
application: `5/` (2030.9), `10/` (2035.9) and `20/` (2045.9).
`*_forecast_points.csv` holds, per transect, the forecast position (`intersectx`, `intersecty`), the
reported distance and the forecast uncertainty (`uncertain0`, m). DSAS 6.1 produced forecasts for
1,457 transects; transects 1–7 intersect only the 2015, 2020 and 2025 shorelines and have none.

DSAS 6.1 reports the distance of a forecast point lying seaward of the baseline as −|distance|; the
code (`src/forecasting/dsas_data.py`) therefore recovers the signed distance by projecting the
forecast point on the transect direction.

## Licence

The data are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).
