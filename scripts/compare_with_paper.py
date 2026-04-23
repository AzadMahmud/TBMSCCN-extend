#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


PAPER = {
    "benchmark": {
        "windows": [0.4, 0.6, 0.8, 1.0, 1.2],
        "acc_mean": [75.70, 84.70, 91.74, 94.78, 96.00],
        "acc_std": [20.87, 18.00, 12.00, 8.47, 7.05],
        "itr_mean": [378.03, 328.88, 291.73, 253.63, 220.60],
        "itr_std": [139.18, 95.75, 56.48, 35.99, 26.42],
    },
    "beta": {
        "windows": [0.4, 0.6, 0.8, 1.0, 1.2],
        "acc_mean": [47.43, 59.95, 69.09, 75.22, 78.94],
        "acc_std": [24.39, 25.98, 25.96, 23.39, 20.96],
        "itr_mean": [193.07, 198.92, 193.29, 179.36, 163.07],
        "itr_std": [133.08, 111.27, 93.89, 74.39, 59.18],
    },
}


def row(dataset: str, tw: float, got: float, expected: float) -> str:
    return f"{dataset:9s} tw={tw:>3.1f}s got={got:>8.2f} paper={expected:>8.2f} delta={got-expected:>8.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reproduced metrics with paper numbers")
    parser.add_argument("--benchmark-metrics", type=Path, required=True)
    parser.add_argument("--beta-metrics", type=Path, required=True)
    args = parser.parse_args()

    metrics = {
        "benchmark": json.loads(args.benchmark_metrics.read_text(encoding="utf-8")),
        "beta": json.loads(args.beta_metrics.read_text(encoding="utf-8")),
    }

    for dataset in ("benchmark", "beta"):
        print(f"\n[{dataset}] Accuracy mean")
        for tw, got, expected in zip(
            PAPER[dataset]["windows"],
            metrics[dataset]["accuracy_mean_by_tw"],
            PAPER[dataset]["acc_mean"],
        ):
            print(row(dataset, tw, float(got), float(expected)))

        print(f"[{dataset}] ITR mean")
        for tw, got, expected in zip(
            PAPER[dataset]["windows"],
            metrics[dataset]["itr_mean_by_tw"],
            PAPER[dataset]["itr_mean"],
        ):
            print(row(dataset, tw, float(got), float(expected)))


if __name__ == "__main__":
    main()
