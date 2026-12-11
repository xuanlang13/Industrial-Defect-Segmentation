"""RGB-only ablation for the existing ImageNet-pretrained ResNet18-UNet+CLAHE.

Run from the SAME Windows CMD project directory as the original experiment:
  python train_resnet18_rgb_ablation.py --data KolektorSDD2 --epochs 20 --batch-size 4

Dependencies: train_unet_baseline.py, train_option_a.py, train_option_b1.py,
              train_resnet18_unet_clahe.py; and existing checkpoints:
              outputs/baseline/best.pt
              outputs/option_b/ResNet18_study/R18_imagenet/best.pt

New arm: R18_RGB, official ImageNet-1K pretrained ResNet18 encoder, RGB ONLY.
Reference: original R18_imagenet, same encoder+decoder, RGB+CLAHE.

CRITICAL CONTROL: both networks use IDENTICAL 4-channel parameter shapes.
The RGB-only network supplies a neutral 4th value (0.5, standardized to ZERO)
instead of calculating CLAHE. This removes CLAHE information without
confounding the comparison with architecture/parameter count changes.

Only the official TRAIN folder is inspected, with the previously SAVED
train/validation filenames. Official TEST is never accessed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from train_unet_baseline import DefectDataset, discover_pairs, loss_fn
from train_option_a import candidate_key, evaluate, set_seed
from train_option_b1 import RGBCLAHEDataset, evaluate_cases
from train_resnet18_unet_clahe import ResNet18UNetCLAHE, new_resnet18


class RGBOnlyResNet18UNet(ResNet18UNetCLAHE):
    """The original architecture with the optional CLAHE *information* removed.

    Network weights and ImageNet RGB normalization match ResNet18UNetCLAHE.
    At the point where CLAHE would be standardized via (v - 0.5) / 0.25,
    substitute v=0.5, giving a zero feature, while consuming RGB tensors only.
    """

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('RGB-only input must have shape N x 3 x H x W')
        neutral = rgb.new_full((rgb.shape[0], 1, *rgb.shape[2:]), 0.5)
        return super().forward(torch.cat((rgb, neutral), dim=1))


def create_rgb_loaders(pairs_train, pairs_val, batch_size, seed):
    labels = [p[2] for p in pairs_train]
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos == 0 or n_neg == 0:
        raise ValueError('Training set requires both positive and negative samples')
    weights = [0.4 / n_pos if label else 0.6 / n_neg for label in labels]
    sampler = WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=len(labels), replacement=True,
        generator=torch.Generator().manual_seed(seed + 100)
    )
    def make(pairs, augment=False, sampler=None):
        return DataLoader(
            DefectDataset(pairs, augment=augment), batch_size=batch_size,
            sampler=sampler, shuffle=False, num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
    return (make(pairs_train, augment=True, sampler=sampler),
            make(pairs_train), make(pairs_val))


def validate_inputs(args, baseline, reference, all_pairs):
    for name, ckpt in [('baseline', baseline), ('R18_imagenet', reference)]:
        for key in ('model', 'train_names', 'val_names'):
            if key not in ckpt:
                raise ValueError(f'{name} checkpoint missing {key}')
    if reference.get('mode') != 'R18_imagenet':
        raise ValueError('Reference must be the R18_imagenet checkpoint, not a B1 checkpoint')
    if reference.get('model_architecture') != 'ResNet18UNetCLAHE_v1':
        raise ValueError('Unexpected reference architecture; do not compare incompatible models')
    if not reference.get('encoder_pretrained', False):
        raise ValueError('Reference encoder was not marked ImageNet-pretrained')
    train_names, val_names = list(reference['train_names']), list(reference['val_names'])
    if baseline['train_names'] != train_names or baseline['val_names'] != val_names:
        raise ValueError('Train/validation split differs from original baseline')
    if len(set(train_names)) != len(train_names) or len(set(val_names)) != len(val_names):
        raise ValueError('Duplicate filenames in saved split')
    if set(train_names) & set(val_names):
        raise ValueError('Train and validation overlap')
    if set(train_names + val_names) != set(all_pairs):
        raise ValueError('Dataset filename set does not match saved train split')
    cfg = reference.get('training_config', {})
    checks = {
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'lr': args.lr, 'fpr_limit': args.fpr_limit,
        'input_channels': 4,
    }
    for key, planned in checks.items():
        old = cfg.get(key)
        if old is None or (abs(old - planned) > 1e-9 if isinstance(planned, float) else old != planned):
            raise ValueError(f'Reference config {key}={old!r}, new run {planned!r}; '
                             'keep both equal for controlled ablation')
    if reference.get('seed') != args.seed or abs(reference.get('threshold', -1) - args.threshold) > 1e-9:
        raise ValueError('Reference uses a different seed or prediction threshold')
    if not reference.get('encoder_conv1_sha256'):
        raise ValueError('Missing ImageNet encoder hash; cannot verify same initialization')
    return train_names, val_names


def positive_case_comparison(output_path, rgb_cases, clahe_cases):
    if set(rgb_cases) != set(clahe_cases):
        raise ValueError('Image filenames mismatch between RGB and CLAHE cases')
    rescued, lost, both_missed, both_found = [], [], [], []
    rows = []
    for name in sorted(rgb_cases):
        rgb, clahe = rgb_cases[name], clahe_cases[name]
        if rgb['gt_positive'] != clahe['gt_positive']:
            raise ValueError('GT-label mismatch between models for ' + name)
        if not rgb['gt_positive']:
            continue
        r, c = bool(rgb['overlaps_gt']), bool(clahe['overlaps_gt'])
        if not r and c:
            group = 'RGB_missed_CLAHE_located'
            rescued.append(name)
        elif r and not c:
            group = 'RGB_located_CLAHE_missed'
            lost.append(name)
        elif not r and not c:
            group = 'both_missed'
            both_missed.append(name)
        else:
            group = 'both_located'
            both_found.append(name)
        rows.append({
            'name': name, 'group': group, 'gt_pixels': rgb['gt_pixels'],
            'RGB_detected_anywhere': int(rgb['detected']),
            'RGB_located_on_GT': int(r), 'RGB_dice': rgb['dice'],
            'RGB_gt_max_prob': rgb['gt_max_prob'], 'RGB_max_prob': rgb['max_prob'],
            'CLAHE_detected_anywhere': int(clahe['detected']),
            'CLAHE_located_on_GT': int(c), 'CLAHE_dice': clahe['dice'],
            'CLAHE_gt_max_prob': clahe['gt_max_prob'], 'CLAHE_max_prob': clahe['max_prob'],
        })
    fields = list(rows[0]) if rows else []
    if fields:
        with output_path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return dict(rescued=rescued, lost=lost, both_missed=both_missed, both_found=both_found)


def main():
    ap = argparse.ArgumentParser(description='Pretrained R18-UNet RGB-only ablation vs existing RGB+CLAHE')
    ap.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    ap.add_argument('--baseline', type=Path, default=Path('outputs/baseline/best.pt'))
    ap.add_argument('--reference', type=Path,
                    default=Path('outputs/option_b/ResNet18_study/R18_imagenet/best.pt'))
    ap.add_argument('--output', type=Path,
                    default=Path('outputs/option_b/ResNet18_RGB_ablation'))
    ap.add_argument('--weights-file', type=Path, default=None,
                    help='Official torchvision ResNet18 ImageNet-1K .pth, for offline use')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--threshold', type=float, default=0.20)
    ap.add_argument('--fpr-limit', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or
        not (0 < args.threshold < 1) or not (0 <= args.fpr_limit <= 1)):
        ap.error('Invalid training parameters')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this training experiment')
    device = torch.device('cuda')

    # Existing split provenance is the only source; never randomly re-split.
    baseline_ckpt = torch.load(args.baseline, map_location='cpu')
    reference_ckpt = torch.load(args.reference, map_location='cpu')
    all_pairs = {p[0].name: p for p in discover_pairs(args.data)}  # ONLY data/train
    train_names, val_names = validate_inputs(args, baseline_ckpt, reference_ckpt, all_pairs)
    pairs_train = [all_pairs[name] for name in train_names]
    pairs_val = [all_pairs[name] for name in val_names]

    set_seed(args.seed)
    pretrained, source, conv_hash = new_resnet18(True, args.weights_file)
    if conv_hash != reference_ckpt['encoder_conv1_sha256']:
        raise RuntimeError('The ImageNet encoder weight hash differs from original R18_imagenet')

    # Match the original R18_imagenet train_arm initialization sequence.
    set_seed(args.seed)
    train_loader, train_eval_loader, val_eval_loader = create_rgb_loaders(
        pairs_train, pairs_val, args.batch_size, args.seed
    )
    model = RGBOnlyResNet18UNet(pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.10
    )
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.output / 'R18_RGB'
    rgb_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = rgb_dir / 'best.pt'
    history = rgb_dir / 'history.csv'

    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print(f'TRAIN: {len(pairs_train)} images ({sum(p[2] for p in pairs_train)} defective); '
          f'VALIDATION: {len(pairs_val)} images ({sum(p[2] for p in pairs_val)} defective)', flush=True)
    print('R18_RGB: same pretrained model/decoder; CLAHE channel replaced by a standardized zero.', flush=True)
    print('Reference R18_imagenet checkpoint remains unchanged. Official TEST not accessed.', flush=True)

    fields = ['epoch', 'train_loss', 'lr', 'recall', 'fnr', 'fpr', 'dice', 'iou',
              'tp', 'fn', 'fp', 'tn']
    best_key, best_epoch = None, None
    with history.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, total_seen = 0.0, 0
            lr_now = optimizer.param_groups[0]['lr']
            for images, masks, _ in train_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=True):
                    loss = loss_fn(model(images), masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item()) * images.shape[0]
                total_seen += images.shape[0]
            scheduler.step()
            metrics = evaluate(model, val_eval_loader, device, args.threshold)
            writer.writerow({'epoch': epoch, 'train_loss': total_loss / total_seen,
                             'lr': lr_now, **metrics})
            handle.flush()
            print(f'[R18_RGB] {epoch:02d}/{args.epochs} | loss={total_loss/total_seen:.4f} '
                  f'FN={metrics["fn"]} FP={metrics["fp"]} '
                  f'FNR={metrics["fnr"]:.2%} FPR={metrics["fpr"]:.2%} '
                  f'Dice={metrics["dice"]:.4f}', flush=True)
            key = candidate_key(metrics, args.fpr_limit)
            if best_key is None or key > best_key:
                best_key, best_epoch = key, epoch
                torch.save({
                    'model': model.state_dict(), 'model_architecture': 'ResNet18UNetRGB_controlled_v1',
                    'mode': 'R18_RGB', 'epoch': epoch, 'seed': args.seed,
                    'threshold': args.threshold, 'val_metrics': metrics,
                    'train_names': train_names, 'val_names': val_names,
                    'encoder_pretrained': True, 'encoder_weights_source': source,
                    'encoder_conv1_sha256': conv_hash,
                    'training_config': {
                        'epochs': args.epochs, 'batch_size': args.batch_size,
                        'lr': args.lr, 'fpr_limit': args.fpr_limit,
                        'loss': 'BCE+Dice', 'input_channels': 3,
                        'network_parameter_channels': 4,
                        'dummy_channel_value_before_standardization': 0.5,
                        'dummy_channel_value_after_standardization': 0.0,
                        'train_augmentation': 'horizontal and vertical flips',
                        'sampling_positive_proportion': 0.4,
                        'rgb_normalization': 'ImageNet mean/std',
                        'comparison_reference': str(args.reference),
                    }
                }, checkpoint)

    selected = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(selected['model'], strict=True)
    rgb_train = evaluate(model, train_eval_loader, device, args.threshold)
    rgb_val = evaluate(model, val_eval_loader, device, args.threshold)
    model.cpu()
    torch.cuda.empty_cache()

    ref_model = ResNet18UNetCLAHE(new_resnet18(False, None)[0])
    ref_model.load_state_dict(reference_ckpt['model'], strict=True)
    ref_model.to(device)
    config = reference_ckpt['training_config']
    c_clip, c_tiles = config['clahe_clip_limit'], config['clahe_tile_grid']
    ref_train_loader = DataLoader(
        RGBCLAHEDataset(pairs_train, clip_limit=c_clip, tile_size=c_tiles),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    ref_val_loader = DataLoader(
        RGBCLAHEDataset(pairs_val, clip_limit=c_clip, tile_size=c_tiles),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    ref_train = evaluate(ref_model, ref_train_loader, device, args.threshold)
    ref_val = evaluate(ref_model, ref_val_loader, device, args.threshold)
    saved = reference_ckpt.get('val_metrics', {})
    if ref_val['fn'] != saved.get('fn') or ref_val['fp'] != saved.get('fp'):
        raise RuntimeError('Original R18_imagenet validation results could not be reproduced')
    if abs(ref_val['dice'] - saved['dice']) > 0.001:
        raise RuntimeError('R18_imagenet Dice does not match stored validation results')
    ref_model.cpu()
    torch.cuda.empty_cache()

    def cases_for(net, pairs, is_rgb):
        net.to(device)
        data = (DefectDataset(pairs) if is_rgb else
                RGBCLAHEDataset(pairs, clip_limit=c_clip, tile_size=c_tiles))
        cases = evaluate_cases(net, pairs, data, device, args.threshold, args.batch_size)
        net.cpu()
        torch.cuda.empty_cache()
        return cases

    reports = []
    all_groups = {}
    for split, pairs in (('train', pairs_train), ('validation', pairs_val)):
        rgb_cases = cases_for(model, pairs, True)
        ref_cases = cases_for(ref_model, pairs, False)
        groups = positive_case_comparison(args.output / f'{split}_defects.csv', rgb_cases, ref_cases)
        all_groups[split] = groups
        reports.append(f'{split.upper()} RGB vs RGB+CLAHE (GT-located):')
        for title, names in groups.items():
            reports.append(f'  {title} ({len(names)}): ' + (', '.join(names) if names else '(none)'))

    def located_fn(split):
        groups = all_groups[split]
        return {'R18_RGB': len(groups['rescued']) + len(groups['both_missed']),
                'R18_imagenet': len(groups['lost']) + len(groups['both_missed'])}

    with (args.output / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'mode', 'best_epoch', 'input', 'train_fn', 'train_fp', 'train_dice',
            'train_located_fn', 'val_fn', 'val_fp', 'val_fnr', 'val_fpr',
            'val_dice', 'val_located_fn', 'checkpoint'
        ])
        writer.writeheader()
        for name, epoch, inp, tm, vm, path in (
            ('R18_RGB', best_epoch, 'RGB', rgb_train, rgb_val, checkpoint),
            ('R18_imagenet', reference_ckpt['epoch'], 'RGB+CLAHE',
             ref_train, ref_val, args.reference)
        ):
            writer.writerow({
                'mode': name, 'best_epoch': epoch, 'input': inp,
                'train_fn': tm['fn'], 'train_fp': tm['fp'], 'train_dice': tm['dice'],
                'train_located_fn': located_fn('train')[name],
                'val_fn': vm['fn'], 'val_fp': vm['fp'],
                'val_fnr': vm['fnr'], 'val_fpr': vm['fpr'], 'val_dice': vm['dice'],
                'val_located_fn': located_fn('validation')[name], 'checkpoint': str(path),
            })

    details = [
        'ResNet18 ImageNet PRETRAINED RGB ablation: same model, same parameter count.',
        'RGB-only fills the unused CLAHE input with 0 in normalized feature space.',
        f'Pretraining source: {source}; encoder conv1 sha256: {conv_hash}',
        f'Threshold={args.threshold}; FPR limit={args.fpr_limit:.1%}; seed={args.seed}.',
        'Image-level detection means ANY predicted pixel; GT-located detection requires overlap.',
        'Checkpoint selection and evaluation both use validation: exploratory only.',
        'Official TEST dataset was NOT accessed.',
        f'R18_RGB: TRAIN FN={rgb_train["fn"]} FP={rgb_train["fp"]}; '
        f'VAL FN={rgb_val["fn"]} FP={rgb_val["fp"]} '
        f'FNR={rgb_val["fnr"]:.3%} FPR={rgb_val["fpr"]:.3%} Dice={rgb_val["dice"]:.4f}.',
        f'R18_RGB+CLAHE: TRAIN FN={ref_train["fn"]} FP={ref_train["fp"]}; '
        f'VAL FN={ref_val["fn"]} FP={ref_val["fp"]} '
        f'FNR={ref_val["fnr"]:.3%} FPR={ref_val["fpr"]:.3%} Dice={ref_val["dice"]:.4f}.',
    ] + reports
    (args.output / 'report.txt').write_text('\n'.join(details) + '\n', encoding='utf-8')
    with (args.output / 'experiment_config.json').open('w', encoding='utf-8') as handle:
        json.dump({
            'method': 'fixed-four-channel-architecture RGB-only control',
            'rgb_dummy_feature_standardized_value': 0.0,
            'reference': str(args.reference), 'weights_source': source,
            'encoder_conv1_sha256': conv_hash, 'seed': args.seed,
            'epochs': args.epochs, 'batch_size': args.batch_size,
            'lr': args.lr, 'threshold': args.threshold,
            'fpr_limit': args.fpr_limit, 'train_count': len(pairs_train),
            'val_count': len(pairs_val), 'official_test_accessed': False,
        }, handle, ensure_ascii=False, indent=2)

    print('\nFinished:', args.output, flush=True)
    print(f'R18_RGB       : FN={rgb_val["fn"]} FP={rgb_val["fp"]} Dice={rgb_val["dice"]:.4f}', flush=True)
    print(f'R18_RGB+CLAHE : FN={ref_val["fn"]} FP={ref_val["fp"]} Dice={ref_val["dice"]:.4f}', flush=True)
    print('Review summary.csv and report.txt. Official test remains untouched.', flush=True)


if __name__ == '__main__':
    main()
