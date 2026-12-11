"""One-shot, frozen, OFFICIAL TEST evaluation for KolektorSDD2.

Execute in the existing Windows CMD project directory:
  python evaluate_frozen_official_test.py --data KolektorSDD2 --batch-size 4

Prerequisites: existing project scripts/checkpoints from the prior experiments.
This script NEVER trains, tunes thresholds, selects checkpoints, or changes weights.
Prediction threshold is locked to 0.20 (the established validation protocol).
Only positive GT test images are exported as visualizations.

IMPORTANT: Run only after deciding on the final model (seed=456 R18-RGB).
The official test result must NOT be used to modify the model/hyperparameters.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_unet_baseline import DefectDataset, UNet, read_cv
from train_option_b1 import RGBCLAHEDataset, UNetRGBCLAHE
from train_resnet18_rgb_ablation import RGBOnlyResNet18UNet
from train_resnet18_unet_clahe import new_resnet18

# This is the PRE-DECLARED, frozen validation decision threshold, not a test-derived value.
THRESHOLD = 0.20
EXPECTED_TEST_TOTAL = 1004
EXPECTED_TEST_POSITIVE = 110
EXPECTED_TEST_NEGATIVE = 894


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: Path
    mode: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_ckpt(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError('Missing saved checkpoint: ' + str(path))
    obj = torch.load(path, map_location='cpu')
    if not isinstance(obj, dict) or 'model' not in obj:
        raise ValueError('Checkpoint missing model state_dict: ' + str(path))
    return obj


def prepare_models(specs: list[ModelSpec]):
    """Strictly validate all checkpoints BEFORE touching official test images/masks."""
    prepared = []
    reference_train = reference_val = None
    for spec in specs:
        checkpoint = load_ckpt(spec.checkpoint)
        train_names, val_names = checkpoint.get('train_names'), checkpoint.get('val_names')
        if not isinstance(train_names, list) or not isinstance(val_names, list):
            raise ValueError(f'{spec.name}: missing frozen train/validation filename metadata')
        if not train_names or not val_names or len(set(train_names)) != len(train_names) or \
           len(set(val_names)) != len(val_names) or set(train_names) & set(val_names):
            raise ValueError(f'{spec.name}: invalid checkpoint split metadata')
        if reference_train is None:
            reference_train, reference_val = train_names, val_names
        elif set(train_names) != set(reference_train) or set(val_names) != set(reference_val):
            raise ValueError(f'{spec.name}: different train/validation split from baseline')

        if spec.mode == 'baseline':
            if checkpoint.get('epoch', 0) < 1:
                raise ValueError('Baseline checkpoint has no valid epoch')
            model = UNet(base=16)
        elif spec.mode == 'B1':
            if checkpoint.get('mode') != 'B1' or abs(float(checkpoint.get('threshold', -1)) - THRESHOLD) > 1e-9:
                raise ValueError('B1 checkpoint mode/threshold mismatch')
            model = UNetRGBCLAHE(base=16)
        elif spec.mode == 'R18_RGB':
            if checkpoint.get('mode') != 'R18_RGB' or checkpoint.get('seed') != 456:
                raise ValueError('Final checkpoint MUST be R18_RGB, seed=456')
            if checkpoint.get('model_architecture') != 'ResNet18UNetRGB_controlled_v1':
                raise ValueError('Unexpected final model architecture')
            if not checkpoint.get('encoder_pretrained', False):
                raise ValueError('Final checkpoint not marked ImageNet pretrained')
            if abs(float(checkpoint.get('threshold', -1)) - THRESHOLD) > 1e-9:
                raise ValueError('Final checkpoint threshold differs from frozen threshold 0.20')
            if checkpoint.get('training_config', {}).get('input_channels') != 3:
                raise ValueError('Final checkpoint RGB input configuration mismatch')
            # Build the SAME architecture, with NO download: all weights are stored in best.pt.
            backbone, _, _ = new_resnet18(False, None)
            model = RGBOnlyResNet18UNet(backbone)
        else:
            raise ValueError('Unsupported model mode: ' + spec.mode)
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        prepared.append({
            'spec': spec, 'checkpoint': checkpoint, 'model': model,
            'sha256': sha256_file(spec.checkpoint),
        })
    return prepared, set(reference_train) | set(reference_val)


def discover_official_test(root: Path, prior_names: set[str]):
    test_dir = root / 'test'
    if not test_dir.is_dir():
        raise FileNotFoundError('Official TEST directory not found: ' + str(test_dir))
    pairs = []
    seen = set()
    for image_path in sorted(test_dir.glob('*.png')):
        if not re.fullmatch(r'\d+', image_path.stem):
            continue
        if image_path.name in seen:
            raise ValueError('Duplicate official TEST image name: ' + image_path.name)
        seen.add(image_path.name)
        if image_path.name in prior_names:
            raise ValueError('Data leakage: TEST filename overlaps checkpoint TRAIN/VAL: ' + image_path.name)
        mask_path = test_dir / (image_path.stem + '_GT.png')
        if not mask_path.is_file():
            raise FileNotFoundError('Missing official test GT mask: ' + str(mask_path))
        mask = read_cv(mask_path, cv2.IMREAD_GRAYSCALE)
        label = int(np.any(mask > 0))
        pairs.append((image_path, mask_path, label))
    n_pos = sum(p[2] for p in pairs)
    n_neg = len(pairs) - n_pos
    expected = (EXPECTED_TEST_TOTAL, EXPECTED_TEST_POSITIVE, EXPECTED_TEST_NEGATIVE)
    actual = (len(pairs), n_pos, n_neg)
    if actual != expected:
        raise ValueError(f'Official test data unexpected: total/positive/negative={actual}; expected={expected}. '
                         'Stopped instead of evaluating a possibly incomplete or modified test set.')
    return pairs


def create_loader(pairs, spec: ModelSpec, batch_size: int, device: torch.device):
    if spec.mode == 'B1':
        ds = RGBCLAHEDataset(pairs, augment=False, clip_limit=2.0, tile_size=8)
    else:
        ds = DefectDataset(pairs, augment=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                      pin_memory=(device.type == 'cuda'))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def safe_div(a: int | float, b: int | float):
    return float(a) / float(b) if b else None


def evaluate_one(item, pairs, batch_size, device, keep_positive_visuals=False):
    spec, model = item['spec'], item['model']
    loader = create_loader(pairs, spec, batch_size, device)
    model = model.to(device).eval()
    case_rows, positive_visuals = [], []
    img_tp = img_fn = img_fp = img_tn = 0
    located_tp = located_fn = 0
    pix_tp = pix_fp = pix_fn = 0
    inference_seconds = 0.0
    positive_dices = []

    total_start = time.perf_counter()
    offset = 0
    with torch.inference_mode():
        for images, masks, labels in loader:
            batch = images.shape[0]
            x = images.to(device, non_blocking=True)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            tic = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(x)
            probs = torch.sigmoid(logits.float())
            if device.type == 'cuda':
                torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - tic

            # Move only the evaluated batch to host, prevent hidden 8GB GPU accumulation.
            probabilities = probs[:, 0].cpu().numpy()
            gt_np = (masks[:, 0].numpy() > 0.5)
            for j in range(batch):
                original_name = pairs[offset + j][0].name
                gt = gt_np[j]
                prob = probabilities[j]
                pred = (prob >= THRESHOLD)
                gt_positive = bool(gt.any())
                if gt_positive != bool(labels[j].item()):
                    raise RuntimeError('GT label mismatch: ' + original_name)
                any_pred = bool(pred.any())
                intersect = int(np.logical_and(gt, pred).sum())
                pred_pixels = int(pred.sum())
                gt_pixels = int(gt.sum())
                gt_located = intersect > 0
                union = gt_pixels + pred_pixels - intersect
                if gt_positive:
                    if any_pred:
                        img_tp += 1
                    else:
                        img_fn += 1
                    if gt_located:
                        located_tp += 1
                    else:
                        located_fn += 1
                    positive_dices.append(safe_div(2 * intersect, gt_pixels + pred_pixels) or 0.0)
                else:
                    if any_pred:
                        img_fp += 1
                    else:
                        img_tn += 1
                pix_tp += intersect
                pix_fp += pred_pixels - intersect
                pix_fn += gt_pixels - intersect
                case_rows.append({
                    'name': original_name, 'gt_positive': int(gt_positive),
                    'gt_pixels': gt_pixels, 'pred_pixels': pred_pixels,
                    'overlap_pixels': intersect,
                    'detected_anywhere': int(any_pred),
                    'located_on_GT': int(gt_located),
                    'image_decision': 'NG' if any_pred else 'OK',
                    'classification': ('TP' if any_pred else 'FN') if gt_positive
                                      else ('FP' if any_pred else 'TN'),
                    'positive_image_dice': (safe_div(2 * intersect, gt_pixels + pred_pixels)
                                            if gt_positive else ''),
                    'positive_image_iou': (safe_div(intersect, union) if gt_positive else ''),
                    'max_prob': float(prob.max()),
                    'GT_max_prob': float(prob[gt].max()) if gt_positive else '',
                })
                if keep_positive_visuals and gt_positive:
                    # Dataset RGB is already letterboxed identically to train/validation.
                    rgb = (images[j, :3].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                    positive_visuals.append((original_name, rgb, gt.copy(), pred.copy(),
                                             np.clip(prob * 255.0, 0, 255).astype(np.uint8),
                                             case_rows[-1]['positive_image_dice'], gt_located))
            offset += batch
    if device.type == 'cuda':
        torch.cuda.synchronize()
    total_seconds = time.perf_counter() - total_start
    if offset != len(pairs):
        raise RuntimeError('Not all TEST files were evaluated')
    if img_tp + img_fn != EXPECTED_TEST_POSITIVE or img_tn + img_fp != EXPECTED_TEST_NEGATIVE:
        raise RuntimeError('Incorrect confusion matrix counts')
    if located_tp > img_tp or located_fn < img_fn:
        raise RuntimeError('Inconsistent GT localization counts')

    d = {
        'model': spec.name,
        'checkpoint': str(spec.checkpoint), 'checkpoint_sha256': item['sha256'],
        'checkpoint_epoch': item['checkpoint'].get('epoch'),
        'checkpoint_seed': item['checkpoint'].get('seed'),
        'threshold': THRESHOLD,
        'total_images': len(pairs), 'positives': EXPECTED_TEST_POSITIVE,
        'negatives': EXPECTED_TEST_NEGATIVE,
        'image_tp': img_tp, 'image_fn': img_fn, 'image_fp': img_fp, 'image_tn': img_tn,
        'image_recall': safe_div(img_tp, img_tp + img_fn),
        'image_fnr': safe_div(img_fn, img_tp + img_fn),
        'image_fpr': safe_div(img_fp, img_fp + img_tn),
        'image_precision': safe_div(img_tp, img_tp + img_fp),
        'GT_located_tp': located_tp, 'GT_located_fn': located_fn,
        'GT_located_recall': safe_div(located_tp, located_tp + located_fn),
        'GT_located_fnr': safe_div(located_fn, located_tp + located_fn),
        'pixel_dice': safe_div(2 * pix_tp, 2 * pix_tp + pix_fp + pix_fn),
        'pixel_iou': safe_div(pix_tp, pix_tp + pix_fp + pix_fn),
        'pixel_precision': safe_div(pix_tp, pix_tp + pix_fp),
        'pixel_recall': safe_div(pix_tp, pix_tp + pix_fn),
        'mean_positive_image_dice': statistics.mean(positive_dices),
        'model_forward_ms_per_image_batch_amortized': inference_seconds / len(pairs) * 1000.0,
        'full_evaluation_images_per_second': safe_div(len(pairs), total_seconds),
    }
    return d, case_rows, positive_visuals


def render_positive_visuals(visuals, outdir: Path):
    """Only positive TEST images; sort misses first, then low Dice to high Dice."""
    outdir.mkdir(parents=True, exist_ok=False)
    visuals.sort(key=lambda v: (int(v[6]), v[5], v[0]))
    for index, (name, rgb, gt, pred, prob_u8, dice, located) in enumerate(visuals, 1):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gt_panel = bgr.copy()
        overlap_panel = bgr.copy()
        gt_u8 = (gt.astype(np.uint8) * 255)
        gt_contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gt_panel, gt_contours, -1, (0, 255, 0), 2)
        only_gt = gt & ~pred
        only_pred = ~gt & pred
        overlap = gt & pred
        # GT-only green, predicted-only red, agreement yellow (BGR).
        overlap_panel[only_gt] = (0, 210, 0)
        overlap_panel[only_pred] = (0, 0, 230)
        overlap_panel[overlap] = (0, 255, 255)
        heat = cv2.applyColorMap(prob_u8, cv2.COLORMAP_VIRIDIS)
        panels = [('Original', bgr), ('GT contour', gt_panel),
                  ('Probability 0-1', heat), ('GT green / Pred red / Overlap yellow', overlap_panel)]
        h, w = bgr.shape[:2]
        canvas = np.full((h + 48, w * 4, 3), 255, dtype=np.uint8)
        for i, (title, panel) in enumerate(panels):
            canvas[48:, i*w:(i+1)*w] = panel
            cv2.putText(canvas, title, (i*w + 7, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{name}   Dice={dice:.4f}   Located={int(located)}',
                    (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        file_path = outdir / f'{index:03d}_{"FN" if not located else "TP"}_{name}'
        ok, encoded = cv2.imencode('.png', canvas)
        if not ok:
            raise RuntimeError('Unable to encode result for ' + name)
        encoded.tofile(str(file_path))


def make_report(rows: list[dict], cases: dict[str, list[dict]], test_dir: Path) -> str:
    out = [
        'KolektorSDD2 — FROZEN ONE-SHOT OFFICIAL TEST',
        'This is the independent, held-out TEST split; never used in training or model selection.',
        f'Test images: {EXPECTED_TEST_TOTAL} (GT-positive {EXPECTED_TEST_POSITIVE}, '
        f'GT-negative {EXPECTED_TEST_NEGATIVE})',
        'Operating threshold: exactly 0.20 for all models. No threshold search on TEST.',
        'Image-level detection: ANY predicted positive pixel (legacy protocol).',
        'GT-located detection: at least one predicted positive pixel overlaps GT.',
        'Pixel Dice / IoU: GLOBAL mask-overlap across all TEST images at 640x256 letterbox.',
        'Model inference timing: GPU-synchronized, batch amortized, excludes image decoding/GT.',
        'Full evaluation throughput: includes image decoding/preprocessing, excludes visualization writing.',
        'NO test-based model/threshold tuning is authorized.',
        '',
    ]
    for row in rows:
        misses = [r['name'] for r in cases[row['model']]
                  if r['gt_positive'] and not r['located_on_GT']]
        false_alarms = [r['name'] for r in cases[row['model']]
                        if not r['gt_positive'] and r['detected_anywhere']]
        wrong_position = [r['name'] for r in cases[row['model']]
                          if r['gt_positive'] and r['detected_anywhere'] and not r['located_on_GT']]
        out += [
            f"MODEL: {row['model']}",
            f"  checkpoint: {row['checkpoint']}",
            f"  checkpoint_sha256: {row['checkpoint_sha256']}",
            f"  TP={row['image_tp']} FN={row['image_fn']} FP={row['image_fp']} TN={row['image_tn']}",
            f"  Image Recall={row['image_recall']:.3%}, FNR={row['image_fnr']:.3%}, FPR={row['image_fpr']:.3%}",
            f"  GT-located Recall={row['GT_located_recall']:.3%}, GT-located FN={row['GT_located_fn']}",
            f"  Pixel Dice={row['pixel_dice']:.4f}, IoU={row['pixel_iou']:.4f}, "
            f"pixel Precision={row['pixel_precision']:.4f}, Recall={row['pixel_recall']:.4f}",
            f"  Mean positive-image Dice={row['mean_positive_image_dice']:.4f}",
            f"  GPU forward {row['model_forward_ms_per_image_batch_amortized']:.2f} ms/image "
            f"(batch amortized)",
            f"  Full evaluation throughput {row['full_evaluation_images_per_second']:.2f} images/sec",
            f"  GT-not-located images ({len(misses)}): " + (', '.join(misses) or '(none)'),
            f"  Wrong-location image-TP cases ({len(wrong_position)}): "
            + (', '.join(wrong_position) or '(none)'),
            f"  Normal-image false alarms ({len(false_alarms)}): "
            + (', '.join(false_alarms) or '(none)'),
            '',
        ]
    by_name = {r['model']: r for r in rows}
    if 'Baseline' in by_name and 'R18_RGB_seed456' in by_name:
        b = by_name['Baseline']
        f = by_name['R18_RGB_seed456']
        out += [
            'FINAL MODEL vs ORIGINAL BASELINE (descriptive, NOT a post-test selection):',
            f"  Delta FN={f['image_fn']-b['image_fn']:+d}; "
            f"Delta FP={f['image_fp']-b['image_fp']:+d}; "
            f"Delta global Dice={f['pixel_dice']-b['pixel_dice']:+.4f}",
            '',
        ]
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Frozen official KolektorSDD2 TEST acceptance')
    ap.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--baseline', type=Path, default=Path('outputs/baseline/best.pt'))
    ap.add_argument('--b1', type=Path, default=Path('outputs/option_b/B1/best.pt'))
    ap.add_argument('--final', type=Path, default=Path(
        'outputs/option_b/ResNet18_input_stability/seed_456/RGB/best.pt'))
    ap.add_argument('--output', type=Path, default=Path('outputs/final_test_frozen'))
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error('--batch-size must be positive')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite or repeat this frozen official TEST run: '
                              + str(args.output) + '. Keep the existing results.')

    specs = [
        ModelSpec('Baseline', args.baseline, 'baseline'),
        ModelSpec('B1', args.b1, 'B1'),
        ModelSpec('R18_RGB_seed456', args.final, 'R18_RGB'),
    ]
    prepared, trained_names = prepare_models(specs)
    # The *entire test* is intentionally first opened AFTER model selection and hash locking.
    manifest = {
        'evaluation': 'one_shot_official_test', 'test_split': 'test',
        'selected_final': 'R18_RGB_seed456', 'selected_by': 'prior TRAIN-derived validation',
        'threshold': THRESHOLD, 'post_test_tuning_permitted': False,
        'expected_test': {'total': EXPECTED_TEST_TOTAL,
                          'positive': EXPECTED_TEST_POSITIVE,
                          'negative': EXPECTED_TEST_NEGATIVE},
        'models': [{'name': x['spec'].name, 'path': str(x['spec'].checkpoint),
                    'sha256': x['sha256'],
                    'epoch': x['checkpoint'].get('epoch'),
                    'seed': x['checkpoint'].get('seed')} for x in prepared],
        'script_sha256': sha256_file(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'frozen_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    pairs = discover_official_test(args.data, trained_names)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Frozen official TEST: {len(pairs)} images; GPU={device.type}; threshold={THRESHOLD}')
    print('This is a ONE-SHOT test. The existing weights and threshold will NOT be changed.', flush=True)
    summary_rows, case_map = [], {}
    positive_fields = ['name','gt_positive','gt_pixels','pred_pixels','overlap_pixels',
                       'detected_anywhere','located_on_GT','image_decision', 'classification',
                       'positive_image_dice','positive_image_iou','max_prob','GT_max_prob']
    for item in prepared:
        row, cases, visuals = evaluate_one(
            item, pairs, args.batch_size, device,
            keep_positive_visuals=(item['spec'].mode == 'R18_RGB'))
        summary_rows.append(row)
        case_map[row['model']] = cases
        if item['spec'].mode == 'R18_RGB':
            write_csv(args.output / 'final_all_cases.csv', cases, positive_fields)
            write_csv(args.output / 'final_positive_cases.csv',
                      [r for r in cases if r['gt_positive']], positive_fields)
            render_positive_visuals(visuals, args.output / 'final_positive_visuals')
        print(f"[{row['model']}] FN={row['image_fn']} FP={row['image_fp']} "
              f"GT-located-FN={row['GT_located_fn']} "
              f"Dice={row['pixel_dice']:.4f} IoU={row['pixel_iou']:.4f}", flush=True)
        # Keep memory bounded on 8GB GPUs.
        item['model'].cpu()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    write_csv(args.output / 'summary.csv', summary_rows, list(summary_rows[0].keys()))
    report = make_report(summary_rows, case_map, args.data / 'test')
    (args.output / 'report.txt').write_text(report, encoding='utf-8')
    print('\nFinished:', args.output)
    print('Upload summary.csv and report.txt. Do not use official TEST results for further tuning.')


if __name__ == '__main__':
    main()
