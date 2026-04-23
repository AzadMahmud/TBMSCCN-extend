#!/usr/bin/env python3
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import py7zr
import requests


BENCHMARK_BASE = "https://bci.med.tsinghua.edu.cn/upload/yijun"
BETA_BASE = "https://bci.med.tsinghua.edu.cn/upload/liubingchuan"


def download_file(url: str, destination: Path, chunk_mb: int = 4) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] exists: {destination}")
        return

    temp_file = destination.with_suffix(destination.suffix + ".part")
    existing = temp_file.stat().st_size if temp_file.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}

    with requests.get(url, stream=True, timeout=60, headers=headers) as response:
        if response.status_code not in (200, 206):
            response.raise_for_status()

        mode = "ab" if existing and response.status_code == 206 else "wb"
        if mode == "wb" and temp_file.exists():
            temp_file.unlink()

        total_size = response.headers.get("Content-Length")
        total_size = int(total_size) + existing if total_size else None

        bytes_written = existing
        chunk_size = chunk_mb * 1024 * 1024
        with open(temp_file, mode) as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                handle.write(chunk)
                bytes_written += len(chunk)
                if total_size:
                    pct = (bytes_written / total_size) * 100
                    print(f"\r[downloading] {destination.name}: {pct:6.2f}%", end="")

    if total_size:
        print()
    temp_file.rename(destination)
    print(f"[ok] downloaded: {destination}")


def extract_benchmark(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        names = archive.getnames()
        target = extract_dir / names[0]
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] extracted: {target}")
            return
        archive.extractall(path=extract_dir)
        print(f"[ok] extracted: {archive_path.name}")


def extract_beta(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        mat_members = [m for m in members if m.name.endswith(".mat")]
        if mat_members:
            last_target = extract_dir / mat_members[-1].name
            if last_target.exists() and last_target.stat().st_size > 0:
                print(f"[skip] extracted: {archive_path.name}")
                return
        archive.extractall(path=extract_dir)
        print(f"[ok] extracted: {archive_path.name}")


def download_benchmark(raw_dir: Path, mat_dir: Path) -> None:
    for subject in range(1, 36):
        name = f"S{subject}.mat.7z"
        url = f"{BENCHMARK_BASE}/{name}"
        archive_path = raw_dir / name
        download_file(url, archive_path)
        extract_benchmark(archive_path, mat_dir)


def download_beta(raw_dir: Path, mat_dir: Path) -> None:
    for start in range(1, 71, 10):
        end = start + 9
        name = f"S{start}-S{end}.tar.gz"
        url = f"{BETA_BASE}/{name}"
        archive_path = raw_dir / name
        download_file(url, archive_path)
        extract_beta(archive_path, mat_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract Tsinghua SSVEP datasets"
    )
    parser.add_argument(
        "--dataset",
        choices=["benchmark", "beta", "all"],
        default="all",
        help="Dataset selection",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("datasets"),
        help="Root directory where raw and extracted files are stored",
    )
    args = parser.parse_args()

    benchmark_raw = args.root / "benchmark_raw"
    benchmark_mat = args.root / "benchmark_mat"
    beta_raw = args.root / "beta_raw"
    beta_mat = args.root / "beta_mat"

    if args.dataset in ("benchmark", "all"):
        print("=== Downloading Benchmark dataset ===")
        download_benchmark(benchmark_raw, benchmark_mat)

    if args.dataset in ("beta", "all"):
        print("=== Downloading BETA dataset ===")
        download_beta(beta_raw, beta_mat)

    print("Done.")


if __name__ == "__main__":
    main()
