# MOS Correlation

Determine how well different metrics correlate with subjective human ratings on
compressed images.

This script evaluates the accuracy of popular perceptual image quality metrics
against human subjective judgments from the CID22 validation set. It computes
objective distortion scores for reference-versus-distorted image pairs with
metrics, then statistically compares the predictions to the subjective mean
bias-corrected opinion scores (MCOS) using rank-order and linear correlation
coefficients.

## Results

| metric              | krcc   | srcc   | pcc    | avg    |
| ------------------- | ------ | ------ | ------ | ------ |
| ssimulacra2         | 0.7093 | 0.8916 | 0.8733 | 0.8247 |
| fssimu2             | 0.708  | 0.891  | 0.8729 | 0.8240 |
| fcvvdp              | 0.6396 | 0.8353 | 0.8277 | 0.7675 |
| psnr_hvs            | 0.6242 | 0.8259 | 0.7874 | 0.7458 |
| vmaf_neg            | 0.5966 | 0.7937 | 0.7736 | 0.7213 |
| butteraugli_p3_i203 | 0.6108 | 0.7929 | 0.7468 | 0.7168 |
| ms_ssim             | 0.5983 | 0.7845 | 0.7641 | 0.7156 |
| ssim                | 0.5977 | 0.788  | 0.7539 | 0.7132 |
| psnr                | 0.4423 | 0.6076 | 0.335  | 0.4616 |

> Note: To normalize for JPEG decoding differences, JPEGs were decoded with
> `djpegli` to PNGs before scoring. I'm personally unsure of which decoder was
> used during the subjective ratings, but standardizing it should be better than
> letting per-tool variance have an effect on scores.

> Note: Because Butteraugli is a smaller-is-better metric, the signs are flipped
> for the statistics reported above.

![Spearman Rank Correlation Coefficient vs Metrics](srcc_v_metric.svg)

## Usage

Dependencies:

- [uv](https://docs.astral.sh/uv/)
- `wget`
- `unzip`
- `djpegli` from [jpegli](https://github.com/google/jpegli)
- `parallel`
- FFmpeg with libvmaf
- `butteraugli_main` from [libjxl](https://github.com/libjxl/libjxl)
- [fcvvdp](https://github.com/halidecx/fcvvdp)
- [fssimu2](https://github.com/halidecx/fssimu2)
- [ssimulacra2](https://github.com/cloudinary/ssimulacra2)

Instructions:

1. Run `./setup.sh` to download & configure Cloudinary's annotated
   [CID22 dataset](https://cloudinary.com/labs/cid22).
2. Run `./mos.py` to get MCOS correlation scores for SSIMULACRA2, the default
   metric.

`mos.py` usage:

```
usage: mos.py [-h] [--csv CSV] [-i BASE_DIR] [-w WORKERS] [-m {butteraugli,fcvvdp,fssimu2,ms_ssim,psnr,psnr_hvs,ssim,ssimulacra2,vmaf_neg}]

Evaluate metrics on the CID22 validation set

options:
  -h, --help            show this help message and exit
  --csv CSV             Path to the CSV containing image pairs
  -i, --base-dir BASE_DIR
                        Base directory containing test images
  -w, --workers WORKERS
                        Number of parallel metric processes (default: cpu count)
  -m, --metric {butteraugli,fcvvdp,fssimu2,ms_ssim,psnr,psnr_hvs,ssim,ssimulacra2,vmaf_neg}
                        Metric to compute (default: ssimulacra2)
```

By default, `--csv` & `-i` will point to the paths produced by `setup.sh`.

## Development

Additional dependencies are `pyrefly` and `ruff`. After making changes, run
`./ruff.sh` and ensure the type checker & linter pass.

## License

This project is developed under the [BSD 3-Clause License](LICENSE).
Contributions welcome, especially for more metrics!
