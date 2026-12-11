# Research workflow

Run these commands from `research/` after installing `requirements.txt` in this directory and extracting the official dataset to the repository root. The scripts build the reference checkpoints used in the stability protocol. Pretrained ResNet-18 initialization is obtained via TorchVision (or supplied with `--weights-file`). This workflow is provided for reproducibility; retraining was outside the release validation.

```sh
python train_unet_baseline.py --data ../KolektorSDD2
python train_option_a.py --data ../KolektorSDD2
python train_option_b1.py --data ../KolektorSDD2
python train_resnet18_unet_clahe.py --data ../KolektorSDD2
python train_resnet18_rgb_ablation.py --data ../KolektorSDD2
python train_r18_input_stability.py --data ../KolektorSDD2
python evaluate_frozen_official_test.py --data ../KolektorSDD2
```

Select model and threshold using training/validation results before running the official test. The evaluator compares Baseline, B1 and the seed-456 RGB checkpoint with threshold 0.20; it writes model hashes and metrics. New training does not guarantee byte-identical weights or the exact historical metrics. The inference release requires the original frozen file; this evaluator accepts compatible research checkpoints.
