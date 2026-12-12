"""Repository paths shared by all analysis scripts.

Every script resolves its inputs and outputs from these locations, so the
repository can be cloned anywhere and run without editing any path.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
DSAS_DIR = DATA / "dsas"                    # DSAS 6.1 outputs, 1990-2025 (seven 5-year runs + full period)
DSAS_FORECAST_DIR = DATA / "dsas_forecast"  # DSAS 6.1 Kalman-filter forecasts (2030, 2035, 2045)

# Outputs go to results/ unless the environment variable SHORELINE_RESULTS names another
# folder (used by tests/quick_test.py so that the test never overwrites results/).
RESULTS = Path(os.environ.get("SHORELINE_RESULTS", ROOT / "results")).resolve()
REGIMES_OUT = RESULTS / "regimes"           # Part A: shoreline-change statistics and response regimes
FORECAST_OUT = RESULTS / "forecasting"      # Part B: hindcasts, projections and DSAS 6.1 comparison


def ensure(path: Path) -> Path:
    """Create a directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
