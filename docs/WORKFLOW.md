# Processing workflow

![Workflow](Workflow_flowchart.png)

## Upstream — MNDWI images and DSAS 6.1 (`gee/`)

`gee/mndwi_landsat_1990_2025.js` (Google Earth Engine) selects one cloud-masked Landsat Collection 2
Level-2 date per target year (February preferred, January–March fallback), computes MNDWI and
exports it as a GeoTIFF (EPSG:32646, 30 m). The shorelines were digitised manually from these images
and analysed with the standalone DSAS 6.1 application (Section 3 of the manuscript). The Python code
starts from the DSAS 6.1 outputs in `data/`.

## Part A — shoreline response regimes (`src/regimes/`)

1. **a1 – response-regime database.** For each transect and each of the seven 5-year intervals,
   the DSAS end-point rate (EPR) is compared with its DSAS uncertainty (EPRunc = 2.83 m/yr for two
   shorelines with 10 m uncertainty): significant erosion if EPR < −EPRunc, significant accretion if
   EPR > EPRunc, otherwise unresolved. From the sequence of interval states the script derives
   erosion and accretion frequencies, cumulative erosion and accretion displacement (CED, CAD), net
   and gross significant displacement (NCD, GSM), the oscillation index (OI) and reversal frequency
   index (RFI), and assigns one of six response regimes. The classification is repeated with 60% and
   80% dominance thresholds to test its stability, and is compared with the 1990–2025 LRR and its 90%
   confidence interval.
2. **a2 – Fig. 4.** Alongshore profiles of the DSAS metrics with a 1-km moving median.
3. **a3 – Fig. 5.** Transition matrices between interval states of consecutive intervals; medians
   of the regime indicators for transects with all seven intervals (Table 3).
4. **a4 – Fig. 6.** Alongshore response fingerprint: regimes, interval EPR and indicators along the coast.
5. **a5 – alongshore continuity.** Runs of consecutive transects with the same regime, their
   length, and the adjacency matrix of regimes (Table 4, S1, S2).
6. **a6 – manuscript tables.** Tables 2, 3, 4, S1 and S2 in the published layout.

`standalone/shoreline_response_3_3_3_4.py` performs steps a1, a3 and a5 in one command-line script
and gives identical tables.

## Part B — forecasting (`src/forecasting/`)

1. **b1 – leakage-free rolling-origin hindcasts.**
   * Origins 2005–2020 (5-yr horizon), 2005–2015 (10-yr) and 2000–2005 (20-yr). A forecast from origin
     *t₀* uses only shorelines up to *t₀*; models are trained only on pairs whose target year is ≤ *t₀*.
     A unit test confirms that no predictor or benchmark reads data after the origin.
   * Eight statistical benchmarks (persistence, historical mean position, EPR of the last interval,
     LRR, recency-weighted LR, Theil–Sen, Kalman filter, damped trend) and seven ML regressors (Ridge, random forest, extra trees,
     histogram gradient boosting, XGBoost, LightGBM, MLP) with hyper-parameters fixed in advance,
     plus their equal-weight ensemble. The ML models predict the 5-year change from 19 predictors;
     10-year forecasts are made directly and recursively, 20-year forecasts recursively.
   * Methods are ranked on the development folds; the 2025 shoreline is evaluated once.
     Confidence intervals come from a 4-km (80-transect) alongshore block bootstrap with 2,000 resamples.
   * Table S8 contrasts this protocol with a look-ahead protocol and with spatial-block
     cross-validation on the 2025 shoreline.
2. **b2 – projections.** The pooled out-of-time errors of each method and horizon define empirical
   predictive distributions around the 2030, 2035 and 2045 forecasts, bounded at −150 m. These give
   the 50% and 90% prediction intervals, the probability of retreat > 100 m, and zone and coast-wide
   summaries.
3. **b3 – comparison with DSAS 6.1.** An LRR-based emulator reproduces the DSAS 6.1 forecasts at the
   2025 origin and gives a DSAS-type uncertainty at the historical origins, whose coverage is evaluated
   out of time. The ML ensemble and DSAS 6.1 forecasts are compared by transect-level direction
   agreement, zone-mean change and potential erosion and accretion areas (change × 50 m spacing).
4. **b4 – Fig. S1.** Schematic of the rolling-origin design.
