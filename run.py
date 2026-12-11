"""Command-line entry point.

  python run.py wesad              # WESAD -> processed/wesad_features.csv
  python run.py inspect-physionet  # plot PhysioNet sessions + write phase table (check it!)
  python run.py physionet          # PhysioNet -> processed/physionet_features.csv
  python run.py analyze            # Objective 1: EDA + feature importance
  python run.py model              # Objective 2: model comparison, top-k, external test
  python run.py all                # everything above, in order

Options: --wesad PATH  --physionet PATH  --force (regenerate physionet_segments.csv)
"""
import argparse
import time
from pathlib import Path

from stressdet import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["wesad", "inspect-physionet", "physionet",
                                      "analyze", "model", "all"])
    ap.add_argument("--wesad", type=Path, default=C.WESAD_DIR)
    ap.add_argument("--physionet", type=Path, default=C.PHYSIONET_DIR)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for d in (C.PROCESSED_DIR, C.RESULTS_DIR, C.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t = time.time()
    if a.stage in ("wesad", "all"):
        from stressdet import wesad
        print("== WESAD feature extraction =="); wesad.build(a.wesad)
    if a.stage in ("inspect-physionet", "all"):
        from stressdet import physionet
        print("== PhysioNet tag inspection =="); physionet.inspect(a.physionet, force=a.force)
    if a.stage in ("physionet", "all"):
        from stressdet import physionet
        print("== PhysioNet feature extraction =="); physionet.build(a.physionet)
    if a.stage in ("analyze", "all"):
        from stressdet import analysis
        print("== Analysis (objective 1) =="); analysis.run()
    if a.stage in ("model", "all"):
        from stressdet import models
        print("== Modeling (objective 2) =="); models.run()
    print(f"\nDone in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
