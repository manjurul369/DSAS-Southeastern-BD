# Manuscript items, scripts and output files

Paths of output files are relative to `results/`. Scripts are run from the repository root.

## Tables

| Item | Content | Script | Output file |
|---|---|---|---|
| Table 1 | Landsat scenes | — (data description) | — |
| Table 2 | Interval DSAS statistics, 1990–2025 | `src/regimes/a6_manuscript_tables.py` (counts from `a1`) | `regimes/07_manuscript_tables/Table_2_interval_statistics.csv` |
| Table 3 | Response regimes, displacement indicators, long-term LRR | `a6` (from `a1` and `a3`) | `regimes/07_manuscript_tables/Table_3_response_regimes.csv` |
| Table 4 | Alongshore continuity of the regimes | `a6` (from `a5`) | `regimes/07_manuscript_tables/Table_4_alongshore_continuity.csv` |
| Table 5 | Out-of-time performance on the held-out 2025 shoreline | `src/forecasting/b1_hindcasts.py` | `forecasting/01_hindcasts/Table_5_heldout_2025_performance.csv` |
| Table 6 | Zone-mean projected change with prediction intervals | `src/forecasting/b2_projections.py` | `forecasting/02_projections/Table_6_zone_projected_change.csv` |
| Table 7 | ML ensemble vs DSAS 6.1 forecasts | `src/forecasting/b3_dsas_comparison.py` | `forecasting/03_dsas_comparison/Table_7_ML_vs_DSAS61_summary.csv` |
| Table S1 | Contiguous regime runs | `a6` (from `a5`) | `regimes/07_manuscript_tables/Table_S1_contiguous_runs.csv` |
| Table S2 | Alongshore adjacency matrix | `a6` (from `a5`) | `regimes/07_manuscript_tables/Table_S2_adjacency_matrix.csv` |
| Table S3 | Predictors of the ML models | `src/forecasting/rolling_origin.py`, `build_features()` | (defined in code) |
| Table S4 | ML models and fixed hyper-parameters | `src/forecasting/rolling_origin.py`, `ml_model_factory()` | (defined in code) |
| Table S5 | Coastal zones | `src/forecasting/zones.py`; `b3` | `forecasting/03_dsas_comparison/Table_S5_zone_delineation.csv` |
| Table S6 | DSAS 6.1 emulator fidelity | `b3` | `forecasting/03_dsas_comparison/Table_S6_DSAS61_emulator_fidelity.csv` |
| Table S7 | Paired block-bootstrap RMSE differences | `b1` | `forecasting/01_hindcasts/Table_S7_paired_bootstrap_differences.csv` |
| Table S8 | Influence of the evaluation protocol | `b1` (spatial-block CV in `spatial_cv.py`) | `forecasting/01_hindcasts/Table_S8_evaluation_protocols.csv` |
| Table S9 | Forecast-error distributions and interval coverage | `b2` | `forecasting/02_projections/Table_S9_error_distribution_and_coverage.csv` |
| Table S10 | Coastline with P(retreat > 100 m) ≥ 0.5; erosion and accretion areas | `b2` | `forecasting/02_projections/Table_S10_critical_retreat_and_area.csv` |

## Figures

| Item | Content | Script | Output file |
|---|---|---|---|
| Fig. 1 | Study area | — (GIS) | — |
| Fig. 2 | Workflow | — (graphics); copy in `docs/Workflow_flowchart.png` | — |
| Fig. 3 | Interval shoreline-change maps | — (GIS) | — |
| Fig. 4 | Alongshore DSAS change metrics | `src/regimes/a2_fig4_dsas_change_metrics.py` | `regimes/06_dsas_change_metrics_figure/Fig4_DSAS_change_metrics_1990_2025.*`; data `Fig4_source_data.csv` |
| Fig. 5 | Transitions between interval states | `src/regimes/a3_fig5_state_transitions.py` | `regimes/04_figures/Fig5_state_transitions_and_regime_signatures_1990_2025.*`; data `Supporting_Figure_Transition_Data.csv` |
| Fig. 6 | Alongshore response fingerprint | `src/regimes/a4_fig6_response_fingerprint.py` | `regimes/04_figures/Fig6_alongshore_response_fingerprint_1990_2025.*` |
| Fig. 7 | Held-out 2025 RMSE with 95% CIs | `b1` | `forecasting/01_hindcasts/Fig7_heldout_2025_rmse_bootstrap.*`; data `heldout_2025_bootstrap_CI.csv` |
| Fig. 8 | Zone fan charts | `b2` | `forecasting/02_projections/Fig8_zone_fan_charts.*` |
| Fig. 9 | Alongshore projected change | `b2` | `forecasting/02_projections/Fig9_alongshore_change_bands.*` |
| Fig. 10 | ML vs DSAS 6.1 forecasts | `b3` | `forecasting/03_dsas_comparison/Fig10_ML_vs_DSAS61.*` |
| Fig. S1 | Rolling-origin design | `src/forecasting/b4_fig_s1_design.py` | `forecasting/04_design_schematic/FigS1_rolling_origin_design.*` |
| Fig. S2 | Alongshore autocorrelation of hindcast errors | `b3` | `forecasting/03_dsas_comparison/FigS2_error_autocorrelation.*` |
| Fig. S3 | Coastal zones | `b3` | `forecasting/03_dsas_comparison/FigS3_zone_delineation_map.*` |
| Fig. S4 | Probability of retreat and CDFs | `b2` | `forecasting/02_projections/FigS4_retreat_probability_and_CDF.*` |
| Fig. S5 | 2045 forecast bands in plan view | `b2` | `forecasting/02_projections/FigS5_map_2045_forecast_band.*` |

The published Figs. 4–6 were assembled from these outputs; panel arrangement and annotation may
differ slightly, but the plotted data are the same.

## Other outputs

| File | Content |
|---|---|
| `regimes/01_tables/01_Transectwise_Integrated_Response_Database.csv` | One row per transect: interval EPR, states, regime, displacement indicators, long-term DSAS statistics (with a data dictionary in `03_methodology/`) |
| `regimes/02_quality_assurance/` | Input and consistency checks of step a1 |
| `regimes/05_alongshore_continuity/` | Runs, continuity summary, adjacency counts, GIS layers |
| `forecasting/01_hindcasts/rolling_origin_all_folds.csv` | Metrics of every method at every rolling origin |
| `forecasting/01_hindcasts/model_selection_development_vs_heldout_2025.csv` | Ranking on development folds and held-out 2025 scores |
| `forecasting/01_hindcasts/spatial_block_cv_2025.csv` | Spatial-block CV scores (Table S8) |
| `forecasting/02_projections/per_transect_forecast_quantiles.csv` | Per-transect point forecasts, 5th–95th percentiles and retreat probabilities for 2030, 2035, 2045, with DSAS 6.1 forecasts |
| `forecasting/03_dsas_comparison/bootstrap_block_length_sensitivity.csv` | Bootstrap CIs with 2-, 4- and 6-km blocks |
| `forecasting/03_dsas_comparison/DSAS_type_uncertainty_coverage_hindcast.csv` | Coverage of the DSAS-type ±U at every origin |
| `forecasting/hindcast_cache.pkl` | Hindcasts and forecasts of step b1, read by steps b2 and b3 |
