#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def show_progress(path: Path, name: str) -> None:
    if not path.exists():
        print(f"{name}: not started ({path})")
        return
    arr = np.load(path)
    total = arr.size
    done = int(np.count_nonzero(~np.isnan(arr)))
    pct = (done / total) * 100 if total else 0.0
    print(f"{name}: {done}/{total} folds complete ({pct:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show reproduction progress")
    parser.add_argument("--repro-dir", type=Path, default=Path("artifacts/repro"))
    args = parser.parse_args()

    show_progress(args.repro_dir / "Accuracy_test_benchmark_individual.npy", "benchmark")
    show_progress(args.repro_dir / "Accuracy_test_beta_individual.npy", "beta")


if __name__ == "__main__":
    main()
