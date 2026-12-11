# Experiment provenance

The results in both READMEs were transcribed from the original frozen-test summary and engineering reports. Only aggregate results and reproducibility metadata are shared.

Official holdout evaluation: 2026-11-20, 1,004 images, threshold 0.20. Lightweight U-Net: TP 77, FN 33, FP 0, TN 894; Dice 0.6089822179, IoU 0.4377961416. Seed-456 RGB ResNet-18 U-Net, epoch 20: TP 93, FN 17, FP 4, TN 890; Dice 0.8099938254, IoU 0.6806635485. Image-level detection uses any positive grid pixel; for this final run all 93 image-level TPs also overlap ground truth. The [frozen manifest](../frozen_manifest.json) records the checkpoint identity.

Engineering benchmark: 100 training-split images selected at evenly spaced positions in sorted filenames, 5 warmups, 100 successful files, artifact audit PASS. Synchronized inference with probability transfer averaged 8.986 ms/image. Mean end-to-end 24.805 ms/image, P95 28.195 ms/image. Wall throughput 40.151 images/s includes CSV writing and Python overhead. The source script reports peak allocated bytes divided by 1024² (178.14 MiB, labeled MB in the original report).

Historical reliability used 43 valid files, 2 deliberately corrupt files and 3 excluded files; all 21 checks passed. This engineering result is separate from model accuracy.

Release validation in the independent directory: frozen SHA-256 and strict model load, CPU forward check, CUDA single-image inference, optional heatmap export and 21/21 batch reliability checks passed. On the original parity input, the decision, maximum probability and pixel counts matched the saved standalone release, and mask and overlay PNGs were byte-identical. No training, full-test evaluation or new throughput benchmark was performed.
