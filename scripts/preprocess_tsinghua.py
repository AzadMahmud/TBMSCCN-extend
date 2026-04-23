#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import hdf5storage
import numpy as np
from scipy.io import loadmat
from scipy.signal import cheb1ord, cheby1, filtfilt, iirnotch


def build_filters(fs: int):
    wp = [8 / (fs / 2), 90 / (fs / 2)]
    ws = [6 / (fs / 2), 100 / (fs / 2)]
    order, wn = cheb1ord(wp, ws, 3, 40)
    bp_b, bp_a = cheby1(order, 0.5, wn, btype="bandpass")

    fo = 50
    q = 35
    notch_b, notch_a = iirnotch(fo, q, fs=fs)
    return (bp_b, bp_a), (notch_b, notch_a)


def preprocess_benchmark(input_dir: Path, out_data: Path, out_label: Path) -> None:
    fs = 250
    channels = [48, 54, 55, 56, 57, 58, 61, 62, 63]
    ch_idx = [c - 1 for c in channels]
    latency_delay = round(0.14 * fs)
    t = 2
    tw = 2

    (bp_b, bp_a), (notch_b, notch_a) = build_filters(fs)

    subject_count = 35
    class_count = 40
    block_count = 6
    trial_count = class_count * block_count
    tw_samples = int(tw * fs)

    eeg_data_total = np.zeros(
        (subject_count, trial_count, len(ch_idx), tw_samples), dtype=np.float32
    )
    eeg_label = np.zeros((subject_count, trial_count), dtype=np.int16)

    start = int(np.floor(0.5 * fs))
    end = int(np.floor(0.5 * fs + latency_delay) + t * fs)

    for sn in range(1, subject_count + 1):
        mat_path = input_dir / f"S{sn}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing subject file: {mat_path}")

        mat_data = loadmat(mat_path)
        data = mat_data["data"]
        eeg = data[ch_idx, start:end, :, :]
        # eeg shape: (ch, samples, target, block)

        count = 0
        for block in range(eeg.shape[3]):
            for target in range(eeg.shape[2]):
                y0 = eeg[:, :, target, block]
                y = filtfilt(notch_b, notch_a, y0.T, axis=0).T

                y_sb = np.zeros((len(ch_idx), t * fs), dtype=np.float64)
                for ch in range(len(ch_idx)):
                    temp = filtfilt(bp_b, bp_a, y[ch, :])
                    y_sb[ch, :] = temp[latency_delay : latency_delay + t * fs]

                eeg_data_total[sn - 1, count, :, :] = y_sb[:, :tw_samples].astype(
                    np.float32
                )
                eeg_label[sn - 1, count] = target + 1
                count += 1

        print(f"[ok] preprocessed Benchmark S{sn}")

    hdf5storage.savemat(
        str(out_data),
        {"EEG_data_total": eeg_data_total},
        format="7.3",
        oned_as="row",
    )
    hdf5storage.savemat(
        str(out_label),
        {"EEG_label": eeg_label},
        format="7.3",
        oned_as="row",
    )

    print(f"[ok] wrote {out_data}")
    print(f"[ok] wrote {out_label}")


def preprocess_beta(
    input_dir: Path, out_data: Path, out_label: Path, tw: float = 0.6
) -> None:
    fs = 250
    channels = [48, 54, 55, 56, 57, 58, 61, 62, 63]
    ch_idx = [c - 1 for c in channels]
    latency_delay = round(0.13 * fs)
    t = 2

    (bp_b, bp_a), (notch_b, notch_a) = build_filters(fs)

    subject_count = 70
    class_count = 40
    block_count = 4
    trial_count = class_count * block_count
    tw_samples = int(tw * fs)

    eeg_data_total = np.zeros(
        (subject_count, trial_count, len(ch_idx), tw_samples), dtype=np.float32
    )
    eeg_label = np.zeros((subject_count, trial_count), dtype=np.int16)

    start = int(np.floor(0.5 * fs))
    end = int(np.floor(0.5 * fs + latency_delay) + t * fs)

    for sn in range(1, subject_count + 1):
        mat_path = input_dir / f"S{sn}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing subject file: {mat_path}")

        mat_data = loadmat(mat_path)
        eeg_raw = mat_data["data"]["EEG"][0, 0]  # (64, 750, 4, 40)
        data = np.transpose(eeg_raw, (0, 1, 3, 2))  # (64, 750, 40, 4)

        eeg = data[ch_idx, start:end, :, :]

        count = 0
        for block in range(eeg.shape[3]):
            for target in range(eeg.shape[2]):
                y0 = eeg[:, :, target, block]
                y = filtfilt(notch_b, notch_a, y0.T, axis=0).T

                y_sb = np.zeros((len(ch_idx), t * fs), dtype=np.float64)
                for ch in range(len(ch_idx)):
                    temp = filtfilt(bp_b, bp_a, y[ch, :])
                    y_sb[ch, :] = temp[latency_delay : latency_delay + t * fs]

                eeg_data_total[sn - 1, count, :, :] = y_sb[:, :tw_samples].astype(
                    np.float32
                )
                eeg_label[sn - 1, count] = target + 1
                count += 1

        print(f"[ok] preprocessed BETA S{sn}")

    hdf5storage.savemat(
        str(out_data),
        {"EEG_data_total": eeg_data_total},
        format="7.3",
        oned_as="row",
    )
    hdf5storage.savemat(
        str(out_label),
        {"EEG_label": eeg_label},
        format="7.3",
        oned_as="row",
    )

    print(f"[ok] wrote {out_data}")
    print(f"[ok] wrote {out_label}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Python preprocessing for Tsinghua datasets"
    )
    parser.add_argument(
        "--dataset",
        choices=["benchmark", "beta"],
        default="benchmark",
        help="Dataset to preprocess",
    )
    parser.add_argument(
        "--benchmark-mat-dir",
        type=Path,
        default=Path("datasets/benchmark_mat"),
        help="Directory containing S1.mat ... S35.mat",
    )
    parser.add_argument(
        "--out-data",
        type=Path,
        default=Path("slid_window_benchmark.mat"),
        help="Output .mat path for EEG_data_total",
    )
    parser.add_argument(
        "--out-label",
        type=Path,
        default=Path("slid_window_benchmark_label.mat"),
        help="Output .mat path for EEG_label",
    )
    parser.add_argument(
        "--beta-mat-dir",
        type=Path,
        default=Path("datasets/beta_mat"),
        help="Directory containing S1.mat ... S70.mat for BETA",
    )
    parser.add_argument(
        "--beta-tw",
        type=float,
        default=0.6,
        help="Time-window length used for BETA preprocessing",
    )
    args = parser.parse_args()

    if args.dataset == "benchmark":
        preprocess_benchmark(args.benchmark_mat_dir, args.out_data, args.out_label)
    else:
        preprocess_beta(
            args.beta_mat_dir, args.out_data, args.out_label, tw=args.beta_tw
        )


if __name__ == "__main__":
    main()
