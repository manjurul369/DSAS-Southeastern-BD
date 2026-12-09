"""Run the complete analysis: Part A (response regimes) and Part B (forecasting).

Usage (from the repository root):
    python run_all.py            # both parts
    python run_all.py --part A   # response regimes only
    python run_all.py --part B   # forecasting only
Each step runs as a separate Python process; the run stops at the first failing step.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "A": ["src/regimes/a1_response_regime_database.py",
          "src/regimes/a2_fig4_dsas_change_metrics.py",
          "src/regimes/a3_fig5_state_transitions.py",
          "src/regimes/a4_fig6_response_fingerprint.py",
          "src/regimes/a5_alongshore_continuity.py",
          "src/regimes/a6_manuscript_tables.py"],
    "B": ["src/forecasting/b1_hindcasts.py",
          "src/forecasting/b2_projections.py",
          "src/forecasting/b3_dsas_comparison.py",
          "src/forecasting/b4_fig_s1_design.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["A", "B"], help="run one part only")
    args = parser.parse_args()
    parts = [args.part] if args.part else ["A", "B"]
    (ROOT / "results").mkdir(exist_ok=True)

    t_all = time.time()
    for part in parts:
        for script in STEPS[part]:
            log = ROOT / "results" / (Path(script).stem + ".log")
            print(f"[{part}] {script} ...", end=" ", flush=True)
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as fh:
                rc = subprocess.run([sys.executable, script], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                print(f"FAILED (exit {rc}); see {log.relative_to(ROOT)}")
                sys.exit(rc)
            print(f"done in {time.time() - t0:.0f} s")
    print(f"All steps finished in {(time.time() - t_all) / 60:.1f} min. Outputs are in results/; "
          "logs are results/<step>.log. Check against the manuscript with: python verify_results.py")


if __name__ == "__main__":
    main()
