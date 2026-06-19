#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "pandas>=3.0.3",
#     "scipy>=1.18.0",
#     "tqdm>=4.68.3",
# ]
# ///
import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from scipy import stats
from tqdm import tqdm

METRICS: list[str] = [
    "butteraugli",
    "fcvvdp",
    "fssimu2",
    "ssimulacra2",
]


def butteraugli(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    try:
        cmd: str = f'butteraugli_main "{src_path}" "{dst_path}" --pnorm 3 --intensity_target 203'
        result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
        butter_outp = str(result.stdout.strip())
        butter_lines = butter_outp.strip().split("\n")
        return float(butter_lines[1].split(":")[1].strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"Error processing {src_path} and {dst_path}: {e}")
        return None


def fcvvdp(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    try:
        cmd = f'fcvvdp "{src_path}" "{dst_path}"'
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd, stderr)
        m = re.search(r"JOD:\s*([\d\.]+)", stderr)
        if m:
            return float(m.group(1))
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"Error processing {src_path} and {dst_path}: {e}")
        return None


def fssimu2(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    try:
        result = subprocess.run(
            ["fssimu2", src_path, dst_path],
            capture_output=True,
            text=True,
            check=True,
        )
        output = result.stderr
        if output is None:
            return None
        return float(output.strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"Error processing {src_path} and {dst_path}: {e}")
        return None


def ssimulacra2(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    try:
        result = subprocess.run(
            ["ssimulacra2", src_path, dst_path],
            capture_output=True,
            text=True,
            check=True,
        )
        output = result.stdout
        if output is None:
            return None
        return float(output.strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"Error processing {src_path} and {dst_path}: {e}")
        return None


def evaluate_predictions(
    csv_path: str,
    base_dir: str,
    workers: int,
) -> None:
    df = pd.read_csv(csv_path)

    src_paths = [os.path.join(base_dir, p) for p in df["reference_img"]]
    dst_paths = [os.path.join(base_dir, p) for p in df["distorted_img"]]

    predictions: list[float | None] = [None] * len(df)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_idx = {
            executor.submit(butteraugli, ref, dist): i
            for i, (ref, dist) in enumerate(zip(src_paths, dst_paths, strict=True))
        }
        for future in tqdm(as_completed(future_to_idx), total=len(future_to_idx)):
            idx = future_to_idx[future]
            predictions[idx] = future.result()

    df["predicted_MCOS"] = predictions
    df_clean = df.dropna(subset=["MCOS", "predicted_MCOS"])

    krcc, _ = stats.kendalltau(df_clean["MCOS"], df_clean["predicted_MCOS"])
    srcc, _ = stats.spearmanr(df_clean["MCOS"], df_clean["predicted_MCOS"])
    pcc, _ = stats.pearsonr(df_clean["MCOS"], df_clean["predicted_MCOS"])

    metrics = {"KRCC": float(krcc), "SRCC": float(srcc), "PCC": float(pcc)}

    print(f"KRCC: {metrics['KRCC']:.4f}")
    print(f"SRCC: {metrics['SRCC']:.4f}")
    print(f"PCC:  {metrics['PCC']:.4f}")

    df.to_csv("predictions_with_correlations.csv", index=False)
    with open("correlation_metrics.txt", "w") as f:
        f.write(f"KRCC: {metrics['KRCC']:.4f}\n")
        f.write(f"SRCC: {metrics['SRCC']:.4f}\n")
        f.write(f"PCC:  {metrics['PCC']:.4f}\n")

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate metrics on the CID22 validation set"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="assets/CID22_validation_set.csv",
        help="Path to the CSV containing image pairs",
    )
    parser.add_argument(
        "-i",
        "--base-dir",
        type=str,
        default="assets/CID22_validation_set",
        help="Base directory containing test images",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel metric processes (default: cpu count)",
    )
    parser.add_argument(
        "-m",
        "--metric",
        type=str,
        default="ssimulacra2",
        choices=METRICS,
        help="Metric to compute (default: ssimulacra2)",
    )
    args = parser.parse_args()

    evaluate_predictions(args.csv, args.base_dir, args.workers)

    print("full results saved to 'predictions_with_correlations.csv'")
    print("correlations saved to 'correlation_metrics.txt'")


if __name__ == "__main__":
    main()
