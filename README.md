# Shoreline response regimes and out-of-time forecast skill — Char Sharat–Patenga coast, Bangladesh (1990–2025)

Code and data for the manuscript

> **Shoreline Response Regimes and Out-of-Time Forecast Skill of Machine-Learning and DSAS-Based Methods along the Char Sharat–Patenga Coast, Bangladesh, 1990–2025** (submitted to *Computers & Geosciences*).

The repository reproduces every table and every data-driven figure of the manuscript from the
Digital Shoreline Analysis System (DSAS 6.1) outputs in `data/`. It has two parts:

| Part | Folder | What it does | Manuscript items |
|---|---|---|---|
| **A** Response regimes | `src/regimes/` | Uncertainty-screened interval states, multi-interval response regimes, cumulative displacement indicators, alongshore continuity | Tables 2–4, S1, S2; Figs. 4–6 |
| **B** Forecasting | `src/forecasting/` | Leakage-free rolling-origin hindcasts of 8 statistical benchmarks and 7 machine-learning models, empirical prediction intervals, projections to 2030/2035/2045, comparison with DSAS 6.1 Kalman-filter forecasts | Tables 5–7, S3–S10; Figs. 7–10, S1–S5 |

`docs/OUTPUTS.md` maps every manuscript table and figure to the script and output file that produce it.
`docs/WORKFLOW.md` describes the processing chain.

## Repository structure

```
├── README.md                 this file
├── LICENSE                   MIT licence
├── CITATION.cff              how to cite the code
├── requirements.txt          pinned Python packages (pip)
├── environment.yml           the same environment for conda / mamba
├── run_all.py                runs Part A and Part B in order
├── verify_results.py         checks the regenerated outputs against the values printed in the manuscript
├── data/
│   ├── README.md             description of the input data
│   ├── dsas/                 DSAS 6.1 outputs: seven 5-year runs (1990–2025) and the 1990–2025 run
│   └── dsas_forecast/        DSAS 6.1 Kalman-filter forecasts (5, 10 and 20 years ahead)
├── docs/
│   ├── OUTPUTS.md            manuscript item → script → output file
│   ├── WORKFLOW.md           processing chain
│   └── Workflow_flowchart.png
├── src/
│   ├── paths.py              all input / output locations (relative to the repository root)
│   ├── regimes/              Part A scripts a1–a6
│   └── forecasting/          Part B modules and scripts b1–b4
└── results/                  created by the scripts (not under version control)
```

### Part A — `src/regimes/`

| Script | Purpose |
|---|---|
| `a1_response_regime_database.py` | Interval states (erosion / unresolved / accretion, \|EPR\| compared with the DSAS EPR uncertainty), response regimes, displacement indicators (CED, CAD, NCD, GSM, OI, RFI), threshold-sensitivity test; transect-wise master database |
| `a2_fig4_dsas_change_metrics.py` | Fig. 4: alongshore EPR, LRR, WLR, NSM, SCE, LR² and 90% CI status |
| `a3_fig5_state_transitions.py` | Fig. 5: transitions between interval states; complete-case regime medians (Table 3) |
| `a4_fig6_response_fingerprint.py` | Fig. 6: alongshore response fingerprint |
| `a5_alongshore_continuity.py` | Contiguous regime runs and adjacency matrix (Table 4, S1, S2) |
| `a6_manuscript_tables.py` | Assembles Tables 2, 3, 4, S1 and S2 in the published layout |

### Part B — `src/forecasting/`

| File | Purpose |
|---|---|
| `dsas_data.py` | Reads the DSAS 6.1 tables into one row per transect; recovers the signed DSAS 6.1 forecast distance |
| `zones.py` | The four coastal zones (Table S5, Fig. S3) |
| `rolling_origin.py` | Predictors (Table S3), benchmarks, machine-learning models with fixed hyper-parameters (Table S4), direct and recursive forecasts, rolling-origin evaluation, 4-km block bootstrap |
| `spatial_cv.py` | Spatial-block cross-validation on the 2025 shoreline (protocol comparison only, Table S8) |
| `uncertainty.py` | Empirical prediction intervals and probability of retreat |
| `dsas_comparison.py` | DSAS 6.1 emulator, coverage of the DSAS-type uncertainty, ML vs DSAS 6.1 agreement and areas |
| `b1_hindcasts.py` | Runs the hindcasts: Table 5, S7, S8; Fig. 7 |
| `b2_projections.py` | Projections with prediction intervals: Table 6, S9, S10; Figs. 8, 9, S4, S5 |
| `b3_dsas_comparison.py` | ML vs DSAS 6.1: Table 7, S5, S6; Figs. 10, S2, S3 |
| `b4_fig_s1_design.py` | Fig. S1: rolling-origin design |

## Requirements

* Python ≥ 3.11 (tested with Python 3.14.6)
* numpy, pandas, scipy, scikit-learn, XGBoost, LightGBM, matplotlib, geopandas, shapely, pyproj, openpyxl.
  The exact tested versions are pinned in `requirements.txt`.
* Any operating system. Tested on macOS 26 (Apple M5, 10 cores, 16 GB RAM). No GPU is needed.
* About 300 MB of free disk space for the outputs.

## Installation

```bash
git clone <repository-url>
cd charsharat-patenga-shoreline
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

or, with conda / mamba:

```bash
conda env create -f environment.yml
conda activate charsharat-shoreline
```

## Running the analysis

Run everything (about 3 minutes on the test machine; the rolling-origin hindcasts take most of the time):

```bash
python run_all.py
```

then check the regenerated numbers against the manuscript:

```bash
python verify_results.py
```

Each step can also be run on its own from the repository root, in this order:

```bash
python src/regimes/a1_response_regime_database.py
python src/regimes/a2_fig4_dsas_change_metrics.py
python src/regimes/a3_fig5_state_transitions.py
python src/regimes/a4_fig6_response_fingerprint.py
python src/regimes/a5_alongshore_continuity.py
python src/regimes/a6_manuscript_tables.py
python src/forecasting/b1_hindcasts.py
python src/forecasting/b2_projections.py
python src/forecasting/b3_dsas_comparison.py
python src/forecasting/b4_fig_s1_design.py
```

`python run_all.py --part A` or `--part B` runs one part only. Part B does not depend on Part A.

## Outputs

All outputs are written to `results/`:

```
results/regimes/       01_tables … 07_manuscript_tables   (Part A)
results/forecasting/   01_hindcasts, 02_projections, 03_dsas_comparison, 04_design_schematic   (Part B)
```

Tables are CSV files (UTF-8); figures are PNG (300–600 dpi) and PDF, and Part A figures also TIFF and SVG.
File names start with the manuscript item they reproduce (for example `Table_5_…csv`, `Fig7_…png`).

## Reproducibility

* Every random process has a fixed seed (`random_state=42` for the models, seed 42 for the bootstrap),
  so repeated runs give identical numbers.
* Forecasts are strictly causal: a forecast issued at origin year *t₀* uses only shorelines observed
  at or before *t₀*, and the models are trained only on pairs whose target year is ≤ *t₀*.
  `b1_hindcasts.py` checks this with a unit test that replaces all later shorelines by random numbers
  and asserts that no predictor or benchmark changes.
* The 2025 shoreline is held out from model selection and evaluated once.
* `verify_results.py` compares the regenerated outputs with the values reported in the manuscript.

## Figures not produced by this code

Fig. 1 (study area), Fig. 2 (workflow flowchart) and Fig. 3 (interval shoreline-change maps) were
prepared in GIS and graphics software from the same DSAS outputs. The upstream steps (Landsat
Collection 2 Level-2 imagery from Google Earth Engine, MNDWI shoreline delineation, and the DSAS 6.1
runs, including its Kalman-filter forecasts) are described in Section 3 of the manuscript; this code
starts from the DSAS 6.1 outputs in `data/`.

## Data

`data/` holds the DSAS 6.1 outputs (transects, shoreline intersections, rate statistics and
Kalman-filter forecasts; WGS 84 / UTM zone 46N, EPSG:32646). See `data/README.md`.
The Landsat Collection 2 images are freely available from Google Earth Engine and the USGS
EarthExplorer (https://earthexplorer.usgs.gov/); acquisition dates are listed in Table 1 of the manuscript.

## Licence

Code: MIT licence (see `LICENSE`). Data in `data/`: CC BY 4.0.

## Contact

[Corresponding author name], [affiliation], [e-mail address]
