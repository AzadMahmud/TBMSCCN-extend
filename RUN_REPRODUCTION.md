# TBMSCCN Reproduction Guide

This guide reproduces the paper-level individual-calibration results on Benchmark and BETA.

## 1) Environment

- Python 3.10
- CUDA GPU recommended

Create environment and install dependencies:

```bash
uv python install 3.10.13
uv venv --python 3.10.13 .venv310
uv pip install --python .venv310/bin/python torch==2.0.1 hdf5storage==0.1.19 scipy==1.11.2 scikit-learn==1.3.1 numpy==1.26.4 py7zr requests tqdm matplotlib pandas
```

## 2) Download datasets

```bash
.venv310/bin/python scripts/download_tsinghua_datasets.py --dataset all --root datasets
```

This fetches and extracts:

- `datasets/benchmark_mat/S1.mat ... S35.mat`
- `datasets/beta_mat/S1.mat ... S70.mat`

## 3) Preprocess in Python

Benchmark preprocessing output:

```bash
.venv310/bin/python scripts/preprocess_tsinghua.py --dataset benchmark --benchmark-mat-dir datasets/benchmark_mat --out-data slid_window_benchmark.mat --out-label slid_window_benchmark_label.mat
```

BETA preprocessing output:

```bash
.venv310/bin/python scripts/preprocess_tsinghua.py --dataset beta --beta-mat-dir datasets/beta_mat --out-data slid_window_beta.mat --out-label slid_window_beta_label.mat --beta-tw 2.0
```

## 4) Run full individual-calibration reproduction

Benchmark (Tw = 0.4:0.2:1.2, 35 subjects, 6 folds, 800 epochs):

```bash
.venv310/bin/python scripts/reproduce_individual_calibration.py --dataset benchmark --data-mat slid_window_benchmark.mat --label-mat slid_window_benchmark_label.mat --windows 0.4 0.6 0.8 1.0 1.2 --epochs 800 --batch-size 64 --output-dir artifacts/repro --device auto
```

BETA (Tw = 0.4:0.2:1.2, 70 subjects, 4 folds, 800 epochs):

```bash
.venv310/bin/python scripts/reproduce_individual_calibration.py --dataset beta --data-mat slid_window_beta.mat --label-mat slid_window_beta_label.mat --windows 0.4 0.6 0.8 1.0 1.2 --epochs 800 --batch-size 64 --output-dir artifacts/repro --device auto
```

The runner is resumable: if interrupted, rerun the same command; completed folds are skipped.

## 5) Check progress and outputs

```bash
.venv310/bin/python scripts/repro_progress.py --repro-dir artifacts/repro
```

Final arrays:

- `artifacts/repro/Accuracy_test_benchmark_individual.npy`
- `artifacts/repro/Accuracy_test_beta_individual.npy`

Summary JSONs:

- `artifacts/repro/metrics_benchmark_individual.json`
- `artifacts/repro/metrics_beta_individual.json`

## 6) Generate paper-vs-reproduced figures

```bash
.venv310/bin/python scripts/generate_paper_comparison_figures.py
```

Generated files:

- `artifacts/figures/figure_benchmark_paper_vs_reproduced.png`
- `artifacts/figures/figure_beta_paper_vs_reproduced.png`
- `artifacts/figures/paper_vs_reproduced_metrics.json`

## Notes

- `Main.py` is kept close to original repo behavior and remains available.
- Reproduction scripts are added alongside original code to support robust end-to-end reruns.
