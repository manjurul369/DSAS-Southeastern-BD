"""Quick test: checks the installation and reproduces key manuscript numbers in under a minute.

The test runs a reduced version of both parts of the analysis on the full DSAS 6.1 data set
and compares the results with the values published in the manuscript:

  1. Input data   - 1,464 transects, eight shoreline epochs (1990-2025), EPR uncertainty
                    of 2.83 m/yr (10 m positional uncertainty, 5-year intervals).
  2. Part A       - runs step a1 (uncertainty-screened states and response regimes) and
                    checks the number of transects in each response regime (Table 3).
  3. Part B       - causality unit test (no predictor or benchmark uses data after the
                    forecast origin), then forecasts the held-out 2025 shoreline from the
                    2020, 2015 and 2005 origins (5-, 10- and 20-year horizons) with the
                    Persistence, LRR (DSAS-type) and Kalman-filter benchmarks and the
                    machine-learning ensemble, and checks the RMSE values of Table 5.

Outputs are written to a temporary folder, so results/ is never modified.

Usage (from the repository root):
    python tests/quick_test.py              # prints PASS/FAIL per check; exit code 0 if all pass
    python tests/quick_test.py --keep DIR   # also keep the Part A outputs in DIR
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "forecasting"))

import dsas_data  # noqa: E402
import rolling_origin as L  # noqa: E402

results = []


def check(name, got, expected):
    ok = got == expected
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {got}" + ("" if ok else f" (expected {expected})"))


def part_a(out_dir):
    """Run step a1 into out_dir and check the regime counts of Table 3."""
    env = dict(os.environ, SHORELINE_RESULTS=str(out_dir))
    log = Path(out_dir) / "a1.log"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, "src/regimes/a1_response_regime_database.py"],
                            cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        results.append(False)
        print(f"  [FAIL] step a1 exited with code {rc}; see {log}")
        return
    summary = pd.read_csv(Path(out_dir) / "regimes" / "01_tables" / "02_Integrated_Response_Regime_Summary.csv")
    n = dict(zip(summary["Response_Regime"], summary["Transects_n"]))
    expected = {"Erosion-dominant oscillation": 715, "Balanced oscillation": 315,
                "Accretion-dominant oscillation": 248, "Persistent retreat": 140,
                "Low-signal / uncertainty-dominated": 16, "Insufficient temporal coverage": 30}
    for regime, value in expected.items():
        check(f"Table 3 {regime} (transects)", int(n.get(regime, -1)), value)


def part_b():
    """Causality test and held-out 2025 RMSE of Table 5."""
    master = dsas_data.load_dsas_data()
    D = L.distance_matrix(master)
    check("Input transects", len(master), 1464)
    check("Shoreline epochs", D.shape[1], 8)

    rng = np.random.default_rng(0)
    causal = True
    for k in range(1, 7):
        D2 = D.copy()
        D2[:, k + 1:] = rng.normal(0, 1e4, D2[:, k + 1:].shape)
        causal &= L.build_features(D, k, master).equals(L.build_features(D2, k, master))
        a, b = L.baseline_predictions(D, k, 5), L.baseline_predictions(D2, k, 5)
        causal &= all(np.allclose(a[m], b[m], equal_nan=True) for m in a)
    check("Causality unit test (no look-ahead)", bool(causal), True)

    # Table 5: RMSE (m) on the held-out 2025 shoreline
    expected = {
        5: {"Persistence (no change)": 159, "LRR (OLS, DSAS-type)": 224, "Kalman filter": 180,
            "ML ensemble (equal-weight mean) [5-yr]": 273},
        10: {"Persistence (no change)": 413, "LRR (OLS, DSAS-type)": 335, "Kalman filter": 347,
             "ML ensemble (equal-weight mean) [recursive 5-yr]": 214,
             "ML ensemble (equal-weight mean) [direct 10-yr]": 240},
        20: {"Persistence (no change)": 532, "LRR (OLS, DSAS-type)": 461, "Kalman filter": 465,
             "ML ensemble (equal-weight mean) [recursive 5-yr]": 574},
    }
    for horizon, methods in expected.items():
        origin = L.TEST_TARGET - horizon
        preds, _ = L.predict_fold(D, master, origin, horizon)
        ko, kt = L.year_to_k(origin), L.year_to_k(L.TEST_TARGET)
        ok = ~np.isnan(D[:, ko]) & ~np.isnan(D[:, kt])
        for p in preds.values():
            ok &= ~np.isnan(p)
        y = D[ok, kt]
        for method, rmse in methods.items():
            got = round(L.metrics(y, preds[method][ok])["RMSE_m"])
            check(f"Table 5 {horizon}-yr {method} RMSE (m)", got, rmse)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", metavar="DIR", help="keep the Part A outputs in this folder")
    args = parser.parse_args()

    t0 = time.time()
    print("Part A - response regimes (step a1)")
    if args.keep:
        part_a(Path(args.keep).resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            part_a(Path(tmp))
    print("Part B - leakage-free forecasting of the held-out 2025 shoreline")
    part_b()

    n_pass = sum(results)
    print(f"\n{n_pass}/{len(results)} checks passed in {time.time() - t0:.0f} s.")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
