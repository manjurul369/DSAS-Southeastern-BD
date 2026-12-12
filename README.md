# Multi-interval shoreline response regimes and multi-horizon forecast evaluation — Char Sharat–Patenga coast, Bangladesh (1990–2025)

Code and data for the article

> **Multi-Interval Shoreline Response Regimes and Multi-Horizon Forecast Evaluation along the Southeastern Coast, Bangladesh (1990–2025)**<br>
> Anindo Paul Sourav<sup>a</sup>, Md Manjurul Islam<sup>b</sup>, Tama Sikder<sup>c</sup>, Mahfuj Ahmed<sup>a</sup>, Arabe Khan<sup>d</sup>, Dhiman Kumer Roy<sup>a,*</sup>
>
> <sup>a</sup> Department of Geology and Mining, University of Barishal, Barishal 8254, Bangladesh<br>
> <sup>b</sup> Department of Soil, Water and Environment, University of Barishal, Barishal 8254, Bangladesh<br>
> <sup>c</sup> Department of Botany, University of Barishal, Barishal 8254, Bangladesh<br>
> <sup>d</sup> Civil and Environmental Engineering, Ritsumeikan University, Japan<br>
> <sup>*</sup> Corresponding author: Dhiman Kumer Roy (dhimans14@yahoo.com)
>
> Submitted to *Computers & Geosciences*.

## Description

The code classifies multi-interval shoreline response regimes and evaluates shoreline forecasts out of
time. Its input is eight Landsat-derived shorelines (February 1990–2025) of the Char Sharat–Patenga coast
(south-eastern Bangladesh), analysed on 1,464 shore-normal transects with the Digital Shoreline
Analysis System (DSAS 6.1, USGS).

| Part | Folder | What it does | Manuscript items |
|---|---|---|---|
| Upstream | `gee/` | Google Earth Engine script that builds the cloud-masked Landsat MNDWI images from which the shorelines were digitised | Section 3.1 |
| **A** Response regimes | `src/regimes/` | Uncertainty-screened interval states, multi-interval response regimes, cumulative displacement indicators, alongshore continuity | Tables 2–4, S1, S2; Figs. 4–6 |
| **B** Forecasting | `src/forecasting/` | Leakage-free rolling-origin hindcasts of 8 statistical benchmarks and 7 machine-learning models, empirical prediction intervals, projections to 2030/2035/2045, comparison with DSAS 6.1 Kalman-filter forecasts | Tables 5–7, S3–S10; Figs. 7–10, S1–S5 |

`docs/OUTPUTS.md` maps every manuscript table and figure to the script and output file that produce
it, and `docs/WORKFLOW.md` describes the processing chain.

## Code availability

| | |
|---|---|
| Name of the code | DSAS-Southeastern-BD (version 1.0.0) |
| Contact | Dhiman Kumer Roy (corresponding author), Department of Geology and Mining, University of Barishal, Barishal 8254, Bangladesh; dhimans14@yahoo.com |
| Hardware requirements | Any computer with ≥ 4 GB RAM; no GPU. Tested on macOS 26, Apple M5 (10 cores), 16 GB RAM |
| Program language | Python 3 (≥ 3.11, tested with 3.14.6); Google Earth Engine JavaScript API (`gee/`) |
| Software required | numpy, pandas, scipy, scikit-learn, XGBoost, LightGBM, matplotlib, geopandas, shapely, pyproj, pyogrio, openpyxl (versions pinned in `requirements.txt`); all open source |
| Program size | About 0.4 MB of source code (≈ 13,000 lines); 94 MB of input data (`data/`) |
| Licence | Code: MIT. Data: CC BY 4.0 |
| Source code | https://github.com/manjurul369/DSAS-Southeastern-BD |

## Quick test

After installation (next section), run from the repository root:

```bash
python tests/quick_test.py
```

The test takes about 15 seconds. It runs a reduced version of both parts on the full data set and
checks the output against the manuscript:

* the input data (1,464 transects, eight shoreline epochs);
* Part A: the number of transects in each of the six response regimes (Table 3);
* Part B: a unit test showing that no predictor or benchmark uses data after the forecast origin, and
  the RMSE of Persistence, LRR (DSAS-type), Kalman filter and the machine-learning ensemble on the
  held-out 2025 shoreline at 5, 10 and 20 years (Table 5).

Expected end of the output:

```
22/22 checks passed in 12 s.
```

The test writes to a temporary folder and does not modify `results/`. Exit code 0 means all checks passed.

## Installation

```bash
git clone https://github.com/manjurul369/DSAS-Southeastern-BD.git
cd DSAS-Southeastern-BD
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

or, with conda / mamba:

```bash
conda env create -f environment.yml
conda activate charsharat-shoreline
```

## Reproducing all results

Run both parts (about 3 minutes on the test machine):

```bash
python run_all.py
```

then compare all regenerated numbers (110 values from Tables 2–7 and S1–S8) with the manuscript:

```bash
python verify_results.py
```

`python run_all.py --part A` or `--part B` runs one part only; Part B does not depend on Part A.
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

## Repository structure

```
├── README.md                 this file
├── LICENSE                   MIT licence
├── CITATION.cff              how to cite the code
├── requirements.txt          pinned Python packages (pip)
├── environment.yml           the same environment for conda / mamba
├── run_all.py                runs Part A and Part B in order
├── verify_results.py         checks the regenerated outputs against the values printed in the manuscript
├── tests/
│   └── quick_test.py         quick test (about 15 s)
├── gee/
│   └── mndwi_landsat_1990_2025.js   Google Earth Engine script: Landsat MNDWI images (upstream step)
├── standalone/
│   └── shoreline_response_3_3_3_4.py   single-file command-line version of Part A (Sections 3.3–3.4)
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

### Upstream step — `gee/`

`mndwi_landsat_1990_2025.js` runs in the Google Earth Engine Code Editor
(https://code.earthengine.google.com). For each target year it selects Landsat Collection 2 Level-2
scenes (Landsat 5 TM 1990–2010, Landsat 8 OLI 2015–2020, Landsat 9 OLI-2 2025) from January to March,
preferring a February date with at least 80% clear coverage. It masks clouds, cloud shadows and
saturated pixels, mosaics scenes of the same date and computes MNDWI. It then exports one GeoTIFF
per year (EPSG:32646, 30 m) and a CSV report of the selected scenes to Google Drive. To run it,
import the study-area polygon as a variable named `aoi`. Shorelines were digitised manually from these
images and analysed with the standalone DSAS 6.1 application; the DSAS outputs are in `data/`, where
the Python code starts.

### Part A — `src/regimes/`

| Script | Purpose |
|---|---|
| `a1_response_regime_database.py` | Interval states (erosion / unresolved / accretion, \|EPR\| compared with the DSAS EPR uncertainty), response regimes, displacement indicators (CED, CAD, NCD, GSM, OI, RFI), threshold-sensitivity test; transect-wise master database |
| `a2_fig4_dsas_change_metrics.py` | Fig. 4: alongshore EPR, LRR, WLR, NSM, SCE, LR² and 90% CI status |
| `a3_fig5_state_transitions.py` | Fig. 5: transitions between interval states; complete-case regime medians (Table 3) |
| `a4_fig6_response_fingerprint.py` | Fig. 6: alongshore response fingerprint |
| `a5_alongshore_continuity.py` | Contiguous regime runs and adjacency matrix (Table 4, S1, S2) |
| `a6_manuscript_tables.py` | Assembles Tables 2, 3, 4, S1 and S2 in the published layout |

`standalone/shoreline_response_3_3_3_4.py` is the same Section 3.3–3.4 analysis (steps a1, a3 and a5)
in one file with a command-line interface, for use with other DSAS data sets. On the data of this
repository it gives tables identical to steps a1, a3 and a5:

```bash
python standalone/shoreline_response_3_3_3_4.py --interval-root data/dsas --output-root results/standalone
```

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

## Outputs

All outputs are written to `results/`:

```
results/regimes/       01_tables … 07_manuscript_tables   (Part A)
results/forecasting/   01_hindcasts, 02_projections, 03_dsas_comparison, 04_design_schematic   (Part B)
```

Tables are CSV files (UTF-8); figures are PNG (300–600 dpi) and PDF, and Part A figures also TIFF and SVG.
File names start with the manuscript item they reproduce (for example `Table_5_…csv`, `Fig7_…png`).
A log of each step is written to `results/<step>.log`.

## Reproducibility

* Every random process has a fixed seed (`random_state=42` for the models, seed 42 for the bootstrap),
  so repeated runs give identical numbers.
* Forecasts are strictly causal: a forecast issued at origin year *t₀* uses only shorelines observed
  at or before *t₀*, and the models are trained only on pairs whose target year is ≤ *t₀*.
  `b1_hindcasts.py` and `tests/quick_test.py` check this with a unit test that replaces all later
  shorelines by random numbers and asserts that no predictor or benchmark changes.
* The 2025 shoreline is held out from model selection and evaluated once.
* `verify_results.py` compares the regenerated outputs with the values reported in the manuscript.

## Figures not produced by this code

Fig. 1 (study area), Fig. 2 (workflow flowchart) and Fig. 3 (interval shoreline-change maps) were
prepared in GIS and graphics software from the same DSAS outputs.

## Data

`data/` holds the DSAS 6.1 outputs (transects, shoreline intersections, rate statistics and
Kalman-filter forecasts; WGS 84 / UTM zone 46N, EPSG:32646). See `data/README.md`.
The Landsat Collection 2 images are freely available from Google Earth Engine and the USGS
EarthExplorer (https://earthexplorer.usgs.gov/); acquisition dates are listed in Table 1 of the manuscript.

## Licence

Code: MIT licence (see `LICENSE`). Data in `data/`: CC BY 4.0.

## Citation

If you use this code or data, please cite the article above and this repository (`CITATION.cff`).
