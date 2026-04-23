#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import hdf5storage
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Net_struct_2 import ContrastiveLoss, Conv_CA


TEMPERATURE = 0.17299
SEED = 20230111


class MyDataset(Dataset):
    def __init__(self, data_tensor: torch.Tensor, template_tensor: torch.Tensor, label_tensor: torch.Tensor):
        assert data_tensor.size(0) == label_tensor.size(0)
        self.data_tensor = data_tensor
        self.template_tensor = template_tensor
        self.label_tensor = label_tensor

    def __getitem__(self, index: int):
        return self.data_tensor[index], self.template_tensor[index], self.label_tensor[index]

    def __len__(self):
        return self.data_tensor.size(0)


def clip_gradient(optimizer: optim.Optimizer, grad_clip: float) -> None:
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_indices(total_trials: int, target: int, cross: int, folds: int, dataset_name: str):
    all_index = np.arange(0, total_trials, 1)
    if dataset_name in ("benchmark", "beta"):
        test_index = np.arange(cross * target, cross * target + target)
    else:
        test_index = all_index[cross::folds]
    train_index = np.setdiff1d(all_index, test_index, True)
    return train_index, test_index


def build_reference(training_data: np.ndarray, training_label: np.ndarray, target: int) -> np.ndarray:
    reference = np.zeros((target, training_data.shape[1], training_data.shape[2]), dtype=np.float32)
    for tg in range(target):
        idx = np.where(training_label == tg)[0]
        if idx.size == 0:
            raise ValueError(f"No training samples for target label {tg}")
        reference[tg, :, :] = np.mean(training_data[idx, :, :], axis=0)
    return np.expand_dims(reference, axis=0)


def train_one_fold(
    subject_data: np.ndarray,
    subject_label: np.ndarray,
    data_length: int,
    target: int,
    cross: int,
    folds: int,
    dataset_name: str,
    end_epoch: int,
    batch_size: int,
    device: str,
) -> tuple[float, float]:
    train_index, test_index = split_indices(subject_data.shape[0], target, cross, folds, dataset_name)

    training_data = subject_data[train_index, :, :]
    test_data = subject_data[test_index, :, :]

    training_label = subject_label[train_index] - np.ones((len(train_index),), dtype=subject_label.dtype)
    test_label = subject_label[test_index] - np.ones((len(test_index),), dtype=subject_label.dtype)

    reference = build_reference(training_data, training_label, target)
    template = np.tile(reference, (training_data.shape[0], 1, 1, 1))
    template_test = np.tile(reference, (test_data.shape[0], 1, 1, 1))

    training_data_t = torch.tensor(training_data, dtype=torch.float32)
    template_t = torch.tensor(template, dtype=torch.float32)
    training_label_t = torch.LongTensor(training_label)

    test_data_t = torch.tensor(test_data, dtype=torch.float32)
    template_test_t = torch.tensor(template_test, dtype=torch.float32)
    test_label_t = torch.LongTensor(test_label)

    training_dataset = MyDataset(training_data_t, template_t, training_label_t)
    train_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
    test_dataset = MyDataset(test_data_t, template_test_t, test_label_t)

    params = {"tw": data_length, "Fs": 250, "cl": target, "ch": 9}
    net = Conv_CA(params).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    criterion_contra = ContrastiveLoss(params=params).to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.003, betas=(0.9, 0.999))

    final_train_acc = 0.0
    final_test_acc = 0.0

    for _ in range(end_epoch):
        net.train()
        correct_num = 0
        data_len = len(training_dataset)

        for x, y, z in train_dataloader:
            signal_1 = x.to(device)
            reference_2 = y.to(device)
            label_1 = z.to(device)

            output, corr = net(signal_1, reference_2)
            cl_loss = criterion(output, label_1)
            contrastive_loss = criterion_contra(corr, label_1, temperature=TEMPERATURE)
            loss = cl_loss + contrastive_loss

            _, predicted = torch.max(output.data, 1)
            correct_num += (predicted == label_1).sum().item()

            net.zero_grad()
            loss.backward()
            clip_gradient(optimizer, 3.0)
            optimizer.step()

        final_train_acc = (correct_num / data_len) * 100

        net.eval()
        with torch.no_grad():
            x_test = test_dataset.data_tensor.to(device)
            y_test = test_dataset.template_tensor.to(device)
            z_test = test_dataset.label_tensor.to(device)
            output_test, _ = net(x_test, y_test)
            _, predict_test = torch.max(output_test.data, 1)
            correct_test = (predict_test == z_test).sum().item()
            final_test_acc = (float(correct_test) / z_test.size(0)) * 100

    return final_train_acc, final_test_acc


def compute_itr(p: np.ndarray, tw: float, targets: int = 40) -> np.ndarray:
    # Paper Eq. (9): T is cue time + recognition time.
    # Benchmark/BETA cue time is 0.5s.
    t = tw + 0.5
    p_clip = np.clip(p / 100.0, 1e-12, 1 - 1e-12)
    itr = (60.0 / t) * (
        np.log2(targets)
        + p_clip * np.log2(p_clip)
        + (1 - p_clip) * np.log2((1 - p_clip) / (targets - 1))
    )
    return itr


def main() -> None:
    parser = argparse.ArgumentParser(description="TBMSCCN individual calibration reproduction")
    parser.add_argument("--dataset", choices=["benchmark", "beta"], required=True)
    parser.add_argument("--data-mat", type=Path, required=True)
    parser.add_argument("--label-mat", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/repro"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device

    if args.dataset == "benchmark":
        sub_no, folds, target = 35, 6, 40
    else:
        sub_no, folds, target = 70, 4, 40

    eeg_data = hdf5storage.loadmat(str(args.data_mat))["EEG_data_total"]
    eeg_label = hdf5storage.loadmat(str(args.label_mat))["EEG_label"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.dataset}_individual"
    accuracy_path = args.output_dir / f"Accuracy_test_{run_name}.npy"
    training_path = args.output_dir / f"Accuracy_training_{run_name}.npy"
    metrics_path = args.output_dir / f"metrics_{run_name}.json"
    log_path = args.output_dir / f"train_{run_name}.log"

    tw_count = len(args.windows)
    if accuracy_path.exists() and training_path.exists():
        test_accuracy_sum = np.load(accuracy_path)
        training_accuracy_sum = np.load(training_path)
    else:
        test_accuracy_sum = np.full((tw_count, sub_no, folds), np.nan, dtype=np.float32)
        training_accuracy_sum = np.full((tw_count, sub_no, folds), np.nan, dtype=np.float32)

    with open(log_path, "a", encoding="utf-8") as log_file:
        for tw_idx, tw in enumerate(args.windows):
            data_length = int(np.round(250 * tw))
            for sub in range(sub_no):
                subject_data = eeg_data[sub, :, :, 0:data_length]
                subject_label = eeg_label[sub, :]
                for cross in range(folds):
                    if not np.isnan(test_accuracy_sum[tw_idx, sub, cross]):
                        continue

                    train_acc, test_acc = train_one_fold(
                        subject_data=subject_data,
                        subject_label=subject_label,
                        data_length=data_length,
                        target=target,
                        cross=cross,
                        folds=folds,
                        dataset_name=args.dataset,
                        end_epoch=args.epochs,
                        batch_size=args.batch_size,
                        device=device,
                    )

                    training_accuracy_sum[tw_idx, sub, cross] = train_acc
                    test_accuracy_sum[tw_idx, sub, cross] = test_acc

                    np.save(training_path, training_accuracy_sum)
                    np.save(accuracy_path, test_accuracy_sum)

                    msg = (
                        f"dataset={args.dataset} tw={tw:.1f} sub={sub} cross={cross} "
                        f"train_acc={train_acc:.2f} test_acc={test_acc:.2f}"
                    )
                    print(msg)
                    log_file.write(msg + "\n")
                    log_file.flush()

    metrics = {
        "dataset": args.dataset,
        "windows": args.windows,
        "accuracy_mean_by_tw": [],
        "accuracy_std_by_tw": [],
        "itr_mean_by_tw": [],
        "itr_std_by_tw": [],
    }

    for i, tw in enumerate(args.windows):
        tw_acc = test_accuracy_sum[i]
        tw_itr = compute_itr(tw_acc, tw, targets=target)
        metrics["accuracy_mean_by_tw"].append(float(np.nanmean(tw_acc)))
        metrics["accuracy_std_by_tw"].append(float(np.nanstd(tw_acc)))
        metrics["itr_mean_by_tw"].append(float(np.nanmean(tw_itr)))
        metrics["itr_std_by_tw"].append(float(np.nanstd(tw_itr)))

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
