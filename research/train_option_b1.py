"""B1 ablation: RGB + CLAHE luminance as a fourth U-Net input channel.

Run from the project directory on Windows CMD:
    python train_option_b1.py --data KolektorSDD2 --checkpoint outputs\baseline\best.pt --epochs 20 --batch-size 4

Reference: A0, trained by train_option_a.py. No hard-example mining, no
photometric augmentation; matches A0's split, sampler, horizontal/vertical
flips, optimizer, scheduler, loss, model selection and threshold.

Input: official *train* part of KolektorSDD2, original baseline checkpoint.
Output: outputs/option_b/B1/{best.pt, history.csv, summary.csv,
        train_defects.csv, validation_defects.csv, case_report.txt}.
The official TEST part is not opened. Original and A0 checkpoints unchanged.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from train_unet_baseline import DefectDataset, UNet, discover_pairs, letterbox, loss_fn, read_cv
from train_option_a import candidate_key, evaluate, set_seed


class RGBCLAHEDataset(Dataset):
    """Original RGB channels plus CLAHE-enhanced Lab L channel.

    CLAHE is computed on the original, *unpadded* image to avoid treating
    letterbox borders as image texture. Spatial transforms of all four channels
    and the mask are identical. No augmentation is used in evaluation.
    """

    def __init__(self, pairs, augment=False, clip_limit=2.0, tile_size=8):
        self.pairs = pairs
        self.augment = augment
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                     tileGridSize=(tile_size, tile_size))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, label = self.pairs[index]
        bgr = read_cv(image_path, cv2.IMREAD_COLOR)
        mask = read_cv(mask_path, cv2.IMREAD_GRAYSCALE)
        if bgr.shape[:2] != mask.shape:
            raise ValueError(f'Image/mask shape mismatch: {image_path}')

        # The RGB branch exactly follows the original baseline geometry.
        lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        enhanced_l = self.clahe.apply(lab_l)
        bgr, padded_mask = letterbox(bgr, mask)
        enhanced_l, _ = letterbox(enhanced_l, mask)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = (padded_mask > 0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                rgb = cv2.flip(rgb, 1)
                enhanced_l = cv2.flip(enhanced_l, 1)
                mask = cv2.flip(mask, 1)
            if random.random() < 0.5:
                rgb = cv2.flip(rgb, 0)
                enhanced_l = cv2.flip(enhanced_l, 0)
                mask = cv2.flip(mask, 0)

        # All input channels are scaled to [0,1].
        x = np.concatenate([rgb, enhanced_l[:, :, None]], axis=2)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(mask[None])).float()
        return x, y, torch.tensor(label, dtype=torch.long)


class UNetRGBCLAHE(UNet):
    def __init__(self, base=16):
        super().__init__(base=base)
        first = self.down1.ops[0]
        self.down1.ops[0] = nn.Conv2d(
            4, first.out_channels, first.kernel_size, stride=first.stride,
            padding=first.padding, dilation=first.dilation,
            groups=first.groups, bias=(first.bias is not None))


def initialize_from_baseline(model, baseline_state):
    """Preserve the original model output at step zero (new channel = zero)."""
    key = 'down1.ops.0.weight'
    state = dict(baseline_state)
    old = state[key]
    if old.ndim != 4 or old.shape[1] != 3 or model.state_dict()[key].shape[1] != 4:
        raise ValueError('Unexpected baseline/CLAHE first convolution dimensions')
    expanded = old.new_zeros(model.state_dict()[key].shape)
    expanded[:, :3, :, :] = old
    state[key] = expanded
    model.load_state_dict(state, strict=True)
    return model


class NamedDataset(Dataset):
    """Add filenames to an evaluation dataset without changing its inputs."""
    def __init__(self, base, pairs):
        self.base, self.pairs = base, pairs

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y, label = self.base[i]
        return x, y, label, self.pairs[i][0].name


@torch.inference_mode()
def evaluate_cases(model, pairs, dataset, device, threshold, batch_size):
    model.eval()
    loader = DataLoader(NamedDataset(dataset, pairs), batch_size=batch_size,
                        shuffle=False, num_workers=0, pin_memory=True)
    rows = {}
    for images, masks, labels, names in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True) > 0.5
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(images)
        probs = torch.sigmoid(logits.float())
        predicted = probs >= threshold
        for j, name in enumerate(names):
            gt_mask = masks[j, 0]
            pred_mask = predicted[j, 0]
            pred_pixels = int(pred_mask.sum().item())
            gt_pixels = int(gt_mask.sum().item())
            overlap = int((pred_mask & gt_mask).sum().item())
            denom = pred_pixels + gt_pixels
            rows[name] = dict(
                gt_positive=bool(labels[j].item()),
                detected=pred_pixels > 0,
                overlaps_gt=overlap > 0,
                gt_pixels=gt_pixels, pred_pixels=pred_pixels,
                overlap_pixels=overlap,
                dice=(2 * overlap / denom) if denom else 1.0,
                max_prob=float(probs[j].max().item()),
                gt_max_prob=float(probs[j, 0][gt_mask].max().item()) if gt_pixels else float('nan'),
            )
    return rows


def compare_cases(outdir, split, reference_cases, b1_cases):
    if set(reference_cases) != set(b1_cases):
        raise ValueError(f'Case filename mismatch in {split}')
    counts = Counter()
    rows = []
    for name in sorted(reference_cases):
        a, b = reference_cases[name], b1_cases[name]
        if a['gt_positive'] != b['gt_positive']:
            raise ValueError(f'GT label disagreement: {name}')
        if not a['gt_positive']:
            continue
        group = ('both_TP' if a['detected'] and b['detected'] else
                 'A0_TP_B1_FN' if a['detected'] else
                 'A0_FN_B1_TP' if b['detected'] else 'both_FN')
        overlap_group = ('both_overlap' if a['overlaps_gt'] and b['overlaps_gt'] else
                         'A0_overlap_B1_no_overlap' if a['overlaps_gt'] else
                         'A0_no_overlap_B1_overlap' if b['overlaps_gt'] else 'both_no_overlap')
        counts[group] += 1
        counts[overlap_group] += 1
        rows.append({
            'name': name, 'decision_group': group, 'overlap_group': overlap_group,
            'A0_detected': int(a['detected']), 'B1_detected': int(b['detected']),
            'A0_overlaps_GT': int(a['overlaps_gt']), 'B1_overlaps_GT': int(b['overlaps_gt']),
            'A0_dice': a['dice'], 'B1_dice': b['dice'],
            'A0_max_prob': a['max_prob'], 'B1_max_prob': b['max_prob'],
            'A0_GT_max_prob': a['gt_max_prob'], 'B1_GT_max_prob': b['gt_max_prob'],
            'GT_pixels': b['gt_pixels'], 'A0_pred_pixels': a['pred_pixels'],
            'B1_pred_pixels': b['pred_pixels'],
        })
    priority = {'A0_FN_B1_TP': 0, 'A0_TP_B1_FN': 1, 'both_FN': 2, 'both_TP': 3}
    rows.sort(key=lambda r: (priority[r['decision_group']], r['B1_dice'], r['name']))
    fields = list(rows[0]) if rows else []
    if fields:
        with (outdir / f'{split}_defects.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return counts, rows


def format_metrics(m):
    return (f'Recall={m["recall"]:.3%}, FNR={m["fnr"]:.3%}, '
            f'FPR={m["fpr"]:.3%}, Dice={m["dice"]:.4f}, '
            f'FN={m["fn"]}, FP={m["fp"]}')


def validate_reference(reference_ckpt, baseline_ckpt, train_names, val_names):
    if reference_ckpt.get('mode') != 'A0':
        raise ValueError('Reference must be the A0 checkpoint from train_option_a.py')
    if reference_ckpt.get('train_names') != train_names or reference_ckpt.get('val_names') != val_names:
        raise ValueError('A0 and baseline train/validation splits differ')
    if reference_ckpt.get('seed') != baseline_ckpt.get('seed', 42):
        raise ValueError('A0 seed does not match the baseline seed')
    if abs(float(reference_ckpt.get('threshold', -1)) - 0.20) > 1e-10:
        raise ValueError('A0 threshold differs from the planned threshold=0.20')


def main():
    p = argparse.ArgumentParser(description='B1: RGB+CLAHE, controlled comparison with A0')
    p.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    p.add_argument('--checkpoint', type=Path, default=Path('outputs/baseline/best.pt'))
    p.add_argument('--reference', type=Path, default=Path('outputs/option_a/A0/best.pt'))
    p.add_argument('--output', type=Path, default=Path('outputs/option_b/B1'))
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--threshold', type=float, default=0.20)
    p.add_argument('--fpr-limit', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--clahe-clip', type=float, default=2.0)
    p.add_argument('--clahe-tiles', type=int, default=8)
    args = p.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or
        args.clahe_clip <= 0 or args.clahe_tiles < 1 or
        not (0 < args.threshold < 1) or not (0 <= args.fpr_limit <= 1)):
        p.error('Invalid training hyperparameters')
    if args.seed != 42 or abs(args.threshold - 0.20) > 1e-10:
        p.error('This experiment fixes seed=42 and threshold=0.20 for A0 comparability')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; training deliberately disabled on CPU')
    device = torch.device('cuda')
    baseline = torch.load(args.checkpoint, map_location='cpu')
    a0 = torch.load(args.reference, map_location='cpu')
    for key in ('model', 'train_names', 'val_names'):
        if key not in baseline or key not in a0:
            raise ValueError(f'Checkpoint missing key: {key}')
    train_names = list(baseline['train_names'])
    val_names = list(baseline['val_names'])
    if len(train_names) != len(set(train_names)) or len(val_names) != len(set(val_names)):
        raise ValueError('Duplicate filenames in split')
    if set(train_names) & set(val_names):
        raise ValueError('Training/validation overlap detected')
    validate_reference(a0, baseline, train_names, val_names)
    by_name = {p[0].name: p for p in discover_pairs(args.data)}
    if (set(train_names + val_names) != set(by_name)):
        raise ValueError('Dataset filename set differs from baseline checkpoint')
    train_pairs = [by_name[name] for name in train_names]
    val_pairs = [by_name[name] for name in val_names]

    set_seed(args.seed)
    labels = [p[2] for p in train_pairs]
    npos, nneg = sum(labels), len(labels)-sum(labels)
    if not npos or not nneg:
        raise ValueError('Training split must contain defects and normal images')
    # Exact A0 sampling schedule (seed + 100, 40%/60% stratified weights).
    weights = [0.4 / npos if label else 0.6 / nneg for label in labels]
    generator = torch.Generator().manual_seed(args.seed + 100)
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                    num_samples=len(labels), replacement=True,
                                    generator=generator)
    training = DataLoader(RGBCLAHEDataset(train_pairs, augment=True,
                            clip_limit=args.clahe_clip, tile_size=args.clahe_tiles),
                          batch_size=args.batch_size, sampler=sampler,
                          num_workers=0, pin_memory=True)
    train_eval = DataLoader(RGBCLAHEDataset(train_pairs, clip_limit=args.clahe_clip,
                                           tile_size=args.clahe_tiles),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    val_eval = DataLoader(RGBCLAHEDataset(val_pairs, clip_limit=args.clahe_clip,
                                         tile_size=args.clahe_tiles),
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=0, pin_memory=True)

    model = initialize_from_baseline(UNetRGBCLAHE(base=16), baseline['model']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                           eta_min=args.lr * 0.10)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    args.output.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.output / 'best.pt'
    history_path = args.output / 'history.csv'
    best_epoch, best_key = None, None
    history_fields = ['epoch', 'train_loss', 'lr', 'recall', 'fnr', 'fpr', 'dice',
                      'iou', 'tp', 'fn', 'fp', 'tn']
    print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'Train {len(train_pairs)} (positive {npos}); '
          f'validation {len(val_pairs)} (positive {sum(p[2] for p in val_pairs)})', flush=True)
    print(f'B1 = RGB + CLAHE Lab-L, clip={args.clahe_clip}, tiles={args.clahe_tiles}x{args.clahe_tiles}')
    print('First three input weights are copied from baseline; fourth initialized to zero.')
    print('A0 sampling, loss, optimizer, LR schedule, and checkpoint selection preserved.')
    print('Official TEST is NOT accessed; baseline and A0 checkpoints unchanged.', flush=True)

    with history_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, total_seen = 0.0, 0
            lr_now = opt.param_groups[0]['lr']
            for images, masks, _ in training:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=True):
                    loss = loss_fn(model(images), masks)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total_loss += float(loss.item()) * images.shape[0]
                total_seen += images.shape[0]
            scheduler.step()
            val = evaluate(model, val_eval, device, args.threshold)
            avg_loss = total_loss / total_seen
            writer.writerow({'epoch': epoch, 'train_loss': avg_loss, 'lr': lr_now, **val})
            f.flush()
            print(f'[B1] {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | '
                  f'Recall={val["recall"]:.3%} FNR={val["fnr"]:.3%} '
                  f'FPR={val["fpr"]:.3%} Dice={val["dice"]:.3f} | '
                  f'FN={val["fn"]} FP={val["fp"]}', flush=True)
            score = candidate_key(val, args.fpr_limit)
            if best_key is None or score > best_key:
                best_key, best_epoch = score, epoch
                torch.save({
                    'model': model.state_dict(), 'epoch': epoch,
                    'val_metrics': val, 'seed': args.seed,
                    'threshold': args.threshold,
                    'train_names': train_names, 'val_names': val_names,
                    'mode': 'B1', 'origin_checkpoint': str(args.checkpoint),
                    'reference_checkpoint': str(args.reference),
                    'training_config': {
                        'epochs': args.epochs, 'lr': args.lr, 'batch_size': args.batch_size,
                        'fpr_limit': args.fpr_limit, 'input_channels': 4,
                        'clahe_clip_limit': args.clahe_clip,
                        'clahe_tile_grid': args.clahe_tiles,
                        'hard_sample_mining': False,
                        'additional_photometric_augmentation': False,
                    },
                }, best_ckpt)

    selected = torch.load(best_ckpt, map_location='cpu')
    model.load_state_dict(selected['model'], strict=True)
    tr = evaluate(model, train_eval, device, args.threshold)
    va = evaluate(model, val_eval, device, args.threshold)
    ref_model = UNet(base=16).to(device)
    ref_model.load_state_dict(a0['model'], strict=True)
    a0_tr = evaluate(ref_model, DataLoader(DefectDataset(train_pairs), batch_size=args.batch_size,
                           shuffle=False, num_workers=0, pin_memory=True), device, args.threshold)
    a0_va = evaluate(ref_model, DataLoader(DefectDataset(val_pairs), batch_size=args.batch_size,
                           shuffle=False, num_workers=0, pin_memory=True), device, args.threshold)

    print(f'\n[B1] BEST EPOCH={best_epoch}, FPR<= {args.fpr_limit:.1%}: '
          f'{"met" if va["fpr"] <= args.fpr_limit else "NOT met"}')
    print(f'A0 TRAIN: {format_metrics(a0_tr)}')
    print(f'B1 TRAIN: {format_metrics(tr)}')
    print(f'A0 VAL  : {format_metrics(a0_va)}')
    print(f'B1 VAL  : {format_metrics(va)}', flush=True)

    # Per-image diagnostics use the same image threshold as the previous runs,
    # and additionally require ground-truth overlap as a stricter localization check.
    reports = []
    for split, pairs in (('train', train_pairs), ('validation', val_pairs)):
        a0_cases = evaluate_cases(ref_model, pairs, DefectDataset(pairs),
                                  device, args.threshold, args.batch_size)
        b1_cases = evaluate_cases(model, pairs, RGBCLAHEDataset(pairs,
                                  clip_limit=args.clahe_clip, tile_size=args.clahe_tiles),
                                  device, args.threshold, args.batch_size)
        counts, rows = compare_cases(args.output, split, a0_cases, b1_cases)
        line = (f'{split.upper()}: positives={len(rows)}; '
                f'both_FN={counts["both_FN"]}, '
                f'A0_FN_B1_TP={counts["A0_FN_B1_TP"]}, '
                f'A0_TP_B1_FN={counts["A0_TP_B1_FN"]}; '
                f'B1_GT_overlap_rescued={counts["A0_no_overlap_B1_overlap"]}, '
                f'B1_GT_overlap_lost={counts["A0_overlap_B1_no_overlap"]}')
        print(line, flush=True)
        reports.append(line)
        for group in ('A0_FN_B1_TP', 'A0_TP_B1_FN', 'both_FN'):
            names = [r['name'] for r in rows if r['decision_group'] == group]
            reports.append(f'  {split}/{group} ({len(names)}): '
                           + (', '.join(names) if names else '(none)'))
    report_path = args.output / 'case_report.txt'
    with report_path.open('w', encoding='utf-8') as f:
        f.write('B1 RGB+CLAHE vs A0 (same train/validation split)\n')
        f.write(f'A0 TRAIN: {format_metrics(a0_tr)}\nB1 TRAIN: {format_metrics(tr)}\n')
        f.write(f'A0 VAL: {format_metrics(a0_va)}\nB1 VAL: {format_metrics(va)}\n')
        f.write('\n'.join(reports) + '\n')
        f.write('TP is image-level any predicted pixel; GT_overlap is a stricter localization indicator.\n')
        f.write('Official TEST was NOT accessed.\n')

    summary_path = args.output / 'summary.csv'
    with summary_path.open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['mode', 'best_epoch', 'train_recall', 'train_fnr', 'train_fpr',
                  'train_fn', 'train_fp', 'val_recall', 'val_fnr', 'val_fpr',
                  'val_fn', 'val_fp', 'val_dice', 'checkpoint']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, epoch, train_metrics, val_metrics, checkpoint in (
            ('A0', a0['epoch'], a0_tr, a0_va, str(args.reference)),
            ('B1', best_epoch, tr, va, str(best_ckpt))):
            writer.writerow({
                'mode': mode, 'best_epoch': epoch,
                'train_recall': train_metrics['recall'], 'train_fnr': train_metrics['fnr'],
                'train_fpr': train_metrics['fpr'], 'train_fn': train_metrics['fn'],
                'train_fp': train_metrics['fp'],
                'val_recall': val_metrics['recall'], 'val_fnr': val_metrics['fnr'],
                'val_fpr': val_metrics['fpr'], 'val_fn': val_metrics['fn'],
                'val_fp': val_metrics['fp'], 'val_dice': val_metrics['dice'],
                'checkpoint': checkpoint,
            })
    print(f'RESULTS: {summary_path}, {report_path}', flush=True)
    print('Validation-driven selection is exploratory. Do NOT use official TEST until strategy is fixed.')


if __name__ == '__main__':
    main()
