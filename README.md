# Industrial Defect Segmentation

[简体中文](README_zh.md)

## Project Overview

A PyTorch prototype for detecting and segmenting surface defects on industrial parts. The final model combines an ImageNet-initialized ResNet-18 encoder with a U-Net decoder. The repository includes a standalone inference CLI and the original training and frozen-evaluation workflows.

## Features

Inspect a single image or a directory, optionally scanning subdirectories. Each image receives an OK/NG decision, an original-resolution binary mask and a defect overlay. Optional heatmaps, CSV results and an artifact audit support review. Batch runs record unreadable files and keep processing the remaining inputs.

## Model Architecture

Images are letterboxed to 640 × 256 (H × W) and converted to RGB. The model applies ImageNet normalization internally. The RGB variant preserves the controlled architecture with a neutral auxiliary channel; it consumes RGB images and does not compute CLAHE. The sigmoid threshold is frozen at 0.20. Any positive pixel on the model grid triggers NG, including padding; the exported mask is restored to the input dimensions.

## Dataset

[KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) contains industrial surface images and pixel annotations. The official test split has 1,004 images: 110 defective and 894 normal. The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); obtain it from ViCoS.

## Experimental Results

Held-out official test split, using threshold 0.20 for both models. No threshold selection on the test set.

| Metric | Lightweight U-Net | ResNet-18 U-Net (RGB, seed 456) |
| --- | ---: | ---: |
| Defect recall | 70.00% | 84.55% |
| Defect miss rate | 30.00% | 15.45% |
| Normal-image false positive rate | 0.00% | 0.45% |
| Global Dice | 0.6090 | 0.8100 |
| Global IoU | 0.4378 | 0.6807 |

Final model: TP 93, FN 17, FP 4, TN 890. Recall improved by 14.55 percentage points. Dice and IoU aggregate pixel overlap on the letterboxed model grid. See [experiment provenance](docs/experiment-provenance.md) and [local visual examples](examples/README.md).

## Installation

Use Python 3.9.25 (verified), PyTorch 2.1.0, TorchVision 0.16.0, NumPy 1.26.4 and OpenCV 4.10.0. Choose matching PyTorch and TorchVision wheels from the [official version matrix](https://pytorch.org/get-started/previous-versions/#v210):

```sh
# CPU: replace cu118 with cpu for the PyTorch wheel index.
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Quick Start

Place the authorized frozen checkpoint at `models/r18_rgb_seed456.pt`. Its SHA-256 is `c0f6257ca30a5dd165a294096c1f64f06a619e87323749a359e66b4d83eed0f5`. Then run:

```sh
python verify_release.py
```

Weights are not included. See [checkpoint details](models/README.md) and the [training and evaluation workflow](research/README.md).

## Single Image Inference

```sh
python run_detector.py --input KolektorSDD2/test/20042.png --output outputs/single --deep-audit
```

## Batch Inference

```sh
python run_detector.py --input KolektorSDD2/test --output outputs/batch --recursive --heatmap --deep-audit
```

CUDA is selected when available; use `--cpu` to force CPU. Repeated runs create separate output directories. The batch command is an inference example; the research evaluator computes the official test metrics.

## Output Format

`predictions.csv` records status, OK/NG, maximum probability, pixel counts, output paths and timing. `masks/` and `overlays/` store PNGs; `heatmaps/` is optional. `run_info.json` records the checkpoint hash, threshold and audit result. `skipped_files.csv` lists excluded files when applicable. If a batch has unreadable images, it records errors and exits with code 2 after processing the other files.

## Performance Benchmark

Historical RTX 4060 Laptop GPU run: 100 training-split inputs, five warmups, sequential inference, mask and overlay PNG export, no heatmap. Mean end-to-end latency: **24.805 ms/image**; P95: **28.195 ms/image**; timed throughput: **40.151 images/s**; PyTorch peak allocated memory: **178.14 MB** (report units). This timing excludes model load and camera acquisition. Historical engineering reliability: **21/21 checks passed**.

## Limitations

This is a research and portfolio prototype evaluated on one benchmark. The frozen operating point missed 17 of 110 defective test images. Padding-only predictions can produce NG even with an empty restored mask; the CSV explicitly flags this case. Production deployment requires validation against the target parts and imaging setup.

## License and Acknowledgements

Project source licensing is pending confirmation of authorship and rights. Dataset files, derived example images and checkpoints are not redistributed. Dependencies are installed separately under their upstream licenses. See [third-party notes](docs/third-party.md).

Dataset credit: Kolektor Group d.o.o. and ViCoS Lab. Cite Jakob Božič, Domen Tabernik and Danijel Skočaj, *Mixed supervision for surface-defect detection: from weakly to fully supervised learning*, Computers in Industry, 2021.
