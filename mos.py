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
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from scipy import stats
from tqdm import tqdm

METRICS: list[str] = [
    "butteraugli",
    "fcvvdp",
    "fmetrics",
    "fssimu2",
    "ms_ssim",
    "psnr",
    "psnr_hvs",
    "ssim",
    "ssimulacra2",
    "vmaf_neg",
]

FM_METRICS: list[str] = [
    "butter",
    "cvvdp",
    "iwssim",
    "msssim",
    "ssimu2",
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


def fmetrics(src_path: str, dst_path: str, metric: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    try:
        cmd = f'fmetrics "{metric}" "{src_path}" "{dst_path}"'
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd, stderr)
        m = re.search(r"^\s*(\d+(?:\.\d+)?)\s*$", stderr, re.MULTILINE)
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


def ms_ssim(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    _, _, ms_ssim, _, _ = compute_ffmpeg_metrics(src_path, dst_path)
    return ms_ssim


def psnr(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    psnr, _, _, _, _ = compute_ffmpeg_metrics(src_path, dst_path)
    return psnr


def psnr_hvs(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    _, _, _, _, psnr_hvs = compute_ffmpeg_metrics(src_path, dst_path)
    return psnr_hvs


def ssim(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    _, ssim, _, _, _ = compute_ffmpeg_metrics(src_path, dst_path)
    return ssim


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


def vmaf_neg(src_path: str, dst_path: str) -> float | None:
    if not (os.path.exists(src_path) and os.path.exists(dst_path)):
        return None
    _, _, _, vmaf, _ = compute_ffmpeg_metrics(src_path, dst_path)
    return vmaf


def compute_ffmpeg_metrics(
    src_path: str, dst_path: str
) -> tuple[float, float, float, float, float]:
    def get_filtergraph(vmaf_log_path: str, do_ms_ssim: bool) -> str:
        return (
            f"[0:v]format=yuv444p,split=3[dist0][dist1][dist2];"
            f"[1:v]format=yuv444p,split=3[ref0][ref1][ref2];"
            f"[dist0][ref0]libvmaf=model=version=vmaf_v0.6.1neg:log_fmt=json:log_path={vmaf_log_path}:feature=name=psnr_hvs{'|name=float_ms_ssim' if do_ms_ssim else ''};"
            "[dist1][ref1]ssim;"
            "[dist2][ref2]psnr"
        )

    ssim: float = 0.0
    psnr: float = 0.0
    ms_ssim: float = 0.0
    vmaf: float = 0.0
    psnr_hvs: float = 0.0

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as vmaf_log:
        vmaf_log_path = vmaf_log.name

    filtergraph = get_filtergraph(vmaf_log_path, True)

    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        dst_path,
        "-i",
        src_path,
        "-lavfi",
        filtergraph,
        "-f",
        "null",
        "-",
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        text=True,
    )
    _, stderr_output = process.communicate()

    with open(vmaf_log_path) as f:
        vmaf_data = json.load(f)
        vmaf = vmaf_data["pooled_metrics"]["vmaf"]["mean"]
        psnr_hvs = vmaf_data["pooled_metrics"]["psnr_hvs"]["mean"]
        ms_ssim = vmaf_data["pooled_metrics"]["float_ms_ssim"]["mean"] * 100
    os.remove(vmaf_log_path)

    ssim_match = re.search(r"SSIM\s+Y:([\d\.]+)", stderr_output)
    if ssim_match:
        ssim = float(ssim_match.group(1)) * 100

    psnr_match = re.search(r"PSNR.*?y:([\d\.]+)", stderr_output)
    if psnr_match:
        psnr = float(psnr_match.group(1))

    return psnr, ssim, ms_ssim, vmaf, psnr_hvs


def evaluate_predictions(
    csv_path: str,
    base_dir: str,
    workers: int,
    metric: str,
    fm_metric: str,
) -> None:
    df = pd.read_csv(csv_path)

    src_paths = [os.path.join(base_dir, p) for p in df["reference_img"]]
    dst_paths = [os.path.join(base_dir, p) for p in df["distorted_img"]]

    predictions: list[float | None] = [None] * len(df)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_idx = {}
        if metric != "fmetrics":
            future_to_idx = {
                executor.submit(globals()[metric], ref, dist): i
                for i, (ref, dist) in enumerate(zip(src_paths, dst_paths, strict=True))
            }
        else:
            future_to_idx = {
                executor.submit(fmetrics, ref, dist, fm_metric): i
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
    parser.add_argument(
        "-fm",
        "--fm-metric",
        type=str,
        default="ssimu2",
        choices=FM_METRICS,
        help="fmetrics metric to compute (default: ssimu2)",
    )
    args = parser.parse_args()

    evaluate_predictions(
        args.csv, args.base_dir, args.workers, args.metric, args.fm_metric
    )

    print("full results saved to 'predictions_with_correlations.csv'")
    print("correlations saved to 'correlation_metrics.txt'")


if __name__ == "__main__":
    main()
