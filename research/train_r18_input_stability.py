"""Matched seed stability study: pretrained ResNet18-UNet RGB vs RGB+CLAHE.

Run in the existing Windows CMD project directory:
  python train_r18_input_stability.py --data KolektorSDD2 --epochs 20 --batch-size 4

Uses the established seed-42 checkpoints, then adds paired seeds 123 and 456.
Only official data/train is read. The untouched official test set is NEVER opened.
The architecture, encoder initial weights, sampler, loss, schedule, train-val split,
checkpoint selection protocol and validation threshold are held fixed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_unet_baseline import DefectDataset, discover_pairs, loss_fn
from train_option_a import candidate_key, evaluate, set_seed
from train_option_b1 import RGBCLAHEDataset, evaluate_cases
from train_resnet18_unet_clahe import (
    ResNet18UNetCLAHE, build_loaders, new_resnet18,
)
from train_resnet18_rgb_ablation import RGBOnlyResNet18UNet, create_rgb_loaders


MODES = ('RGB', 'CLAHE')
MAIN_FIELDS = [
    'seed', 'mode', 'best_epoch', 'val_tp', 'val_fn', 'val_fp', 'val_tn',
    'val_fnr', 'val_fpr', 'val_dice', 'val_located_fn', 'checkpoint',
]
HISTORY_FIELDS = [
    'epoch', 'train_loss', 'lr', 'recall', 'fnr', 'fpr', 'dice', 'iou',
    'tp', 'fn', 'fp', 'tn',
]


def load_checkpoint(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Required checkpoint not found: {path}')
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint, dict) or 'model' not in checkpoint:
        raise ValueError(f'Invalid checkpoint format: {path}')
    return checkpoint


def validate_setup(args, baseline, ref_rgb, ref_clahe, all_pairs):
    if set(args.seeds) & {42} or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Additional seeds must be distinct and exclude reference seed 42')
    for ckpt, label, expected_mode in (
        (ref_rgb, 'R18_RGB', 'R18_RGB'),
        (ref_clahe, 'R18_imagenet', 'R18_imagenet'),
    ):
        if ckpt.get('mode') != expected_mode or ckpt.get('seed') != 42:
            raise ValueError(f'{label}: must be the existing seed-42 checkpoint')
        if not ckpt.get('encoder_pretrained'):
            raise ValueError(f'{label}: expected ImageNet-pretrained encoder')
        if ckpt.get('epoch', 0) < 1:
            raise ValueError(f'{label}: invalid best epoch')
        if abs(float(ckpt.get('threshold', -1)) - args.threshold) > 1e-9:
            raise ValueError(f'{label}: prediction threshold mismatch')
        cfg = ckpt.get('training_config', {})
        for key, value in (('epochs', args.epochs), ('batch_size', args.batch_size),
                           ('lr', args.lr), ('fpr_limit', args.fpr_limit)):
            got = cfg.get(key)
            if got is None or (abs(got - value) > 1e-9 if isinstance(value, float)
                               else got != value):
                raise ValueError(f'{label}: config {key}={got!r} differs from {value!r}')
    if ref_clahe.get('model_architecture') != 'ResNet18UNetCLAHE_v1':
        raise ValueError('Unexpected CLAHE architecture')
    if ref_rgb.get('model_architecture') != 'ResNet18UNetRGB_controlled_v1':
        raise ValueError('Unexpected RGB architecture')
    if ref_rgb.get('encoder_conv1_sha256') != ref_clahe.get('encoder_conv1_sha256'):
        raise ValueError('Reference runs used different pretrained encoder weights')
    train_names = list(ref_clahe.get('train_names', []))
    val_names = list(ref_clahe.get('val_names', []))
    for other in (baseline, ref_rgb):
        if other.get('train_names') != train_names or other.get('val_names') != val_names:
            raise ValueError('Reference checkpoint train/validation splits are inconsistent')
    if not train_names or not val_names or len(set(train_names)) != len(train_names) \
            or len(set(val_names)) != len(val_names) or set(train_names) & set(val_names):
        raise ValueError('Split empty, duplicated, or overlapping')
    if set(train_names) | set(val_names) != set(all_pairs):
        raise ValueError('On-disk training filename set differs from saved checkpoint')
    cfg = ref_clahe['training_config']
    if (abs(cfg.get('clahe_clip_limit', -1) - args.clahe_clip) > 1e-9 or
            cfg.get('clahe_tile_grid') != args.clahe_tiles):
        raise ValueError('CLAHE preprocessing parameters differ from reference')
    if args.output.resolve() == args.reference_rgb.parent.resolve() or \
            args.output.resolve() == args.reference_clahe.parent.resolve():
        raise ValueError('Output location must not overwrite reference checkpoints')
    return ([all_pairs[name] for name in train_names],
            [all_pairs[name] for name in val_names])


def make_model(mode, backbone):
    if mode == 'RGB':
        return RGBOnlyResNet18UNet(backbone)
    if mode == 'CLAHE':
        return ResNet18UNetCLAHE(backbone)
    raise ValueError(mode)


def build_mode_loaders(mode, train_pairs, val_pairs, args, seed):
    if mode == 'RGB':
        return create_rgb_loaders(train_pairs, val_pairs, args.batch_size, seed)
    return build_loaders(train_pairs, val_pairs, args.batch_size, seed,
                         args.clahe_clip, args.clahe_tiles)


def defect_cases(model, mode, pairs, args, device):
    # Deliberately process GT-positive images only in per-case analysis.
    positives = [p for p in pairs if p[2]]
    if mode == 'RGB':
        ds = DefectDataset(positives)
    else:
        ds = RGBCLAHEDataset(positives, clip_limit=args.clahe_clip,
                             tile_size=args.clahe_tiles)
    cases = evaluate_cases(model, positives, ds, device, args.threshold,
                           args.batch_size)
    if set(cases) != {p[0].name for p in positives}:
        raise RuntimeError('Per-case evaluation did not cover all positive images')
    return cases


def compare_one_run(seed, models, train_pairs, val_pairs, args, device,
                    expected_metrics=None):
    rows = []
    positive_cases = {}
    for mode in MODES:
        model, checkpoint, path = models[mode]
        model.to(device)
        _, _, val_loader = build_mode_loaders(mode, train_pairs, val_pairs, args, seed)
        metrics = evaluate(model, val_loader, device, args.threshold)
        saved = checkpoint.get('val_metrics', {})
        if expected_metrics:
            for k in ('fn', 'fp'):
                if k not in saved or metrics[k] != saved[k]:
                    raise RuntimeError(f'Seed {seed} {mode}: validation {k} mismatch '
                                       f'(computed {metrics[k]}, saved {saved.get(k)}).')
            if abs(metrics['dice'] - saved.get('dice', -1)) > 0.002:
                raise RuntimeError(f'Seed {seed} {mode}: Dice mismatch')
        positive_cases[mode] = defect_cases(model, mode, val_pairs, args, device)
        located_fn = sum(not c['overlaps_gt'] for c in positive_cases[mode].values())
        rows.append({
            'seed': seed, 'mode': mode, 'best_epoch': checkpoint['epoch'],
            'val_tp': metrics['tp'], 'val_fn': metrics['fn'], 'val_fp': metrics['fp'],
            'val_tn': metrics['tn'], 'val_fnr': metrics['fnr'],
            'val_fpr': metrics['fpr'], 'val_dice': metrics['dice'],
            'val_located_fn': located_fn, 'checkpoint': str(path),
        })
        model.cpu()
        torch.cuda.empty_cache()
    return rows, positive_cases


def train_one_mode(mode, seed, pretrained_backbone, train_pairs, val_pairs, args, device, weight_hash):
    # Both modes start from the SAME ImageNet encoder and same random decoder seed.
    set_seed(seed)
    train_loader, _, val_loader = build_mode_loaders(
        mode, train_pairs, val_pairs, args, seed)
    model = make_model(mode, copy.deepcopy(pretrained_backbone)).to(device)
    # Reset the augmentation/dataloader RNG identically between paired arms.
    set_seed(seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    out = args.output / f'seed_{seed}' / mode
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / 'best.pt'
    history_path = out / 'history.csv'
    best_key = None
    with history_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            count = 0
            lr_now = opt.param_groups[0]['lr']
            for image, mask, _ in train_loader:
                image = image.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=True):
                    loss = loss_fn(model(image), mask)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                running_loss += float(loss.item()) * image.shape[0]
                count += image.shape[0]
            sch.step()
            val = evaluate(model, val_loader, device, args.threshold)
            writer.writerow({'epoch': epoch, 'train_loss': running_loss / count,
                             'lr': lr_now, **val})
            f.flush()
            print(f'[seed={seed} {mode}] {epoch:02d}/{args.epochs} | '
                  f'FN={val["fn"]}, FP={val["fp"]}, Dice={val["dice"]:.4f}',
                  flush=True)
            key = candidate_key(val, args.fpr_limit)
            if best_key is None or key > best_key:
                best_key = key
                torch.save({
                    'model': model.state_dict(),
                    'model_architecture': (
                        'ResNet18UNetRGB_controlled_v1' if mode == 'RGB'
                        else 'ResNet18UNetCLAHE_v1'),
                    'mode': 'R18_RGB' if mode == 'RGB' else 'R18_imagenet',
                    'seed': seed, 'epoch': epoch, 'val_metrics': val,
                    'threshold': args.threshold,
                    'train_names': [p[0].name for p in train_pairs],
                    'val_names': [p[0].name for p in val_pairs],
                    'encoder_pretrained': True,
                    'encoder_weights_source': 'ResNet18_Weights.IMAGENET1K_V1',
                    'encoder_conv1_sha256': weight_hash,
                    'training_config': {
                        'epochs': args.epochs, 'batch_size': args.batch_size,
                        'lr': args.lr, 'fpr_limit': args.fpr_limit,
                        'loss': 'BCE+Dice',
                        'clahe_clip_limit': args.clahe_clip,
                        'clahe_tile_grid': args.clahe_tiles,
                        'sampling_positive_proportion': 0.4,
                        'train_augmentation': 'horizontal and vertical flips',
                        'input_channels': (3 if mode == 'RGB' else 4),
                        'network_parameter_channels': 4,
                        'rgb_dummy_fourth_channel': (mode == 'RGB'),
                    },
                }, ckpt_path)
    ckpt = load_checkpoint(ckpt_path)
    model.load_state_dict(ckpt['model'], strict=True)
    model.cpu()
    torch.cuda.empty_cache()
    return model, ckpt, ckpt_path


def save_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description='Paired R18 RGB vs CLAHE stability')
    ap.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    ap.add_argument('--baseline', type=Path, default=Path('outputs/baseline/best.pt'))
    ap.add_argument('--reference-rgb', type=Path,
                    default=Path('outputs/option_b/ResNet18_RGB_ablation/R18_RGB/best.pt'))
    ap.add_argument('--reference-clahe', type=Path,
                    default=Path('outputs/option_b/ResNet18_study/R18_imagenet/best.pt'))
    ap.add_argument('--weights-file', type=Path, default=None,
                    help='Optional local official ResNet18 ImageNet weights')
    ap.add_argument('--output', type=Path,
                    default=Path('outputs/option_b/ResNet18_input_stability'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[123, 456])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--threshold', type=float, default=0.20)
    ap.add_argument('--fpr-limit', type=float, default=0.01)
    ap.add_argument('--clahe-clip', type=float, default=2.0)
    ap.add_argument('--clahe-tiles', type=int, default=8)
    args = ap.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or
            args.clahe_clip <= 0 or args.clahe_tiles < 1 or
            not 0 < args.threshold < 1 or not 0 <= args.fpr_limit <= 1):
        ap.error('Invalid experiment parameters')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; training was NOT started')
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = load_checkpoint(args.baseline)
    ref = {
        'RGB': load_checkpoint(args.reference_rgb),
        'CLAHE': load_checkpoint(args.reference_clahe),
    }
    all_pairs_list = discover_pairs(args.data)  # ONLY official train/
    all_pairs = {p[0].name: p for p in all_pairs_list}
    if len(all_pairs) != len(all_pairs_list):
        raise ValueError('Duplicate numeric filenames in training dataset')
    pairs_train, pairs_val = validate_setup(
        args, baseline, ref['RGB'], ref['CLAHE'], all_pairs)
    device = torch.device('cuda')

    set_seed(42)
    backbone, source, weight_hash = new_resnet18(True, args.weights_file)
    if weight_hash != ref['CLAHE']['encoder_conv1_sha256']:
        raise RuntimeError('Downloaded / local pretrained weights differ from prior experiment')
    print('CUDA:', torch.cuda.get_device_name(0))
    print('VALIDATION:', len(pairs_val), 'images, positive:', sum(p[2] for p in pairs_val))
    print('Using existing seed-42 checkpoints; training extra paired seeds:', args.seeds)
    print('No official test files accessed.')

    all_rows, all_cases = [], {}
    original_models = {}
    for mode in MODES:
        set_seed(42)
        net = make_model(mode, copy.deepcopy(backbone))
        net.load_state_dict(ref[mode]['model'], strict=True)
        original_models[mode] = (net, ref[mode],
                                 args.reference_rgb if mode == 'RGB'
                                 else args.reference_clahe)
    rows, cases = compare_one_run(
        42, original_models, pairs_train, pairs_val, args, device, expected_metrics=True)
    all_rows += rows
    all_cases[42] = cases
    save_csv(args.output / 'paired_runs.csv', MAIN_FIELDS, all_rows)

    for seed in args.seeds:
        models = {}
        for mode in MODES:
            models[mode] = train_one_mode(
                mode, seed, backbone, pairs_train, pairs_val, args, device, weight_hash)
        rows, cases = compare_one_run(seed, models, pairs_train, pairs_val, args, device,
                                     expected_metrics=True)
        all_rows += rows
        all_cases[seed] = cases
        save_csv(args.output / 'paired_runs.csv', MAIN_FIELDS, all_rows)
        print(f'Seed {seed} finished; intermediate results written.', flush=True)
        del models
        torch.cuda.empty_cache()

    paired_rows, case_rows = [], []
    report_lines = [
        'ResNet18 pretrained RGB vs RGB+CLAHE: paired-seed experiment',
        'All model selection and metrics use same TRAIN-derived validation split.',
        'Original paired seed 42 reused. New paired seeds: ' + ', '.join(map(str, args.seeds)),
        'Threshold=0.20; validation FP constraint <=1%; official TEST untouched.',
        'GT-located requires overlap with actual defect; image TP allows any prediction.',
    ]
    for seed in [42] + args.seeds:
        by_mode = {r['mode']: r for r in all_rows if r['seed'] == seed}
        r, c = by_mode['RGB'], by_mode['CLAHE']
        rgb_cases, cl_cases = all_cases[seed]['RGB'], all_cases[seed]['CLAHE']
        rescued, lost, both_missed = [], [], []
        for name in sorted(rgb_cases):
            a, b = rgb_cases[name], cl_cases[name]
            if not a['gt_positive'] or not b['gt_positive']:
                raise RuntimeError(f'Unexpected normal case in positive-only comparison: {name}')
            if not a['overlaps_gt'] and b['overlaps_gt']:
                group = 'CLAHE_rescued'
                rescued.append(name)
            elif a['overlaps_gt'] and not b['overlaps_gt']:
                group = 'CLAHE_newly_missed'
                lost.append(name)
            elif not a['overlaps_gt'] and not b['overlaps_gt']:
                group = 'both_missed'
                both_missed.append(name)
            else:
                group = 'both_located'
            case_rows.append({
                'seed': seed, 'filename': name, 'group': group,
                'RGB_located': int(a['overlaps_gt']),
                'CLAHE_located': int(b['overlaps_gt']),
                'RGB_image_TP': int(a['detected']),
                'CLAHE_image_TP': int(b['detected']),
                'RGB_dice': a['dice'], 'CLAHE_dice': b['dice'],
            })
        paired_rows.append({
            'seed': seed,
            'RGB_FN': r['val_fn'], 'CLAHE_FN': c['val_fn'],
            'CLAHE_minus_RGB_FN': c['val_fn'] - r['val_fn'],
            'RGB_FP': r['val_fp'], 'CLAHE_FP': c['val_fp'],
            'CLAHE_minus_RGB_FP': c['val_fp'] - r['val_fp'],
            'RGB_Dice': r['val_dice'], 'CLAHE_Dice': c['val_dice'],
            'CLAHE_minus_RGB_Dice': c['val_dice'] - r['val_dice'],
            'RGB_located_FN': r['val_located_fn'],
            'CLAHE_located_FN': c['val_located_fn'],
            'CLAHE_rescued': len(rescued),
            'CLAHE_newly_missed': len(lost),
        })
        report_lines += [
            f'Seed {seed}: RGB FN={r["val_fn"]} FP={r["val_fp"]} Dice={r["val_dice"]:.4f}; '
            f'CLAHE FN={c["val_fn"]} FP={c["val_fp"]} Dice={c["val_dice"]:.4f}.',
            f'  CLAHE GT-located rescued ({len(rescued)}): ' + (', '.join(rescued) or '(none)'),
            f'  CLAHE GT-located newly missed ({len(lost)}): ' + (', '.join(lost) or '(none)'),
            f'  Both GT-missed ({len(both_missed)}): ' + (', '.join(both_missed) or '(none)'),
        ]
    save_csv(args.output / 'paired_comparison.csv', list(paired_rows[0]), paired_rows)
    save_csv(args.output / 'positive_cases.csv', list(case_rows[0]), case_rows)

    n = len(paired_rows)
    diff_fn = sum(r['CLAHE_minus_RGB_FN'] for r in paired_rows) / n
    diff_fp = sum(r['CLAHE_minus_RGB_FP'] for r in paired_rows) / n
    diff_dice = sum(r['CLAHE_minus_RGB_Dice'] for r in paired_rows) / n
    better_fn = sum(r['CLAHE_FN'] < r['RGB_FN'] for r in paired_rows)
    report_lines += [
        f'Average CLAHE-RGB: FN={diff_fn:+.3f} images, FP={diff_fp:+.3f} images, '
        f'Dice={diff_dice:+.4f}.',
        f'CLAHE fewer missed defect images in {better_fn}/{n} paired seeds.',
        'Validation-selected checkpoints are exploratory; this is not independent test evidence.',
        'No claim of statistically significant improvement from only three paired seeds.',
    ]
    (args.output / 'report.txt').write_text('\n'.join(report_lines) + '\n', encoding='utf-8')
    (args.output / 'experiment_config.json').write_text(json.dumps({
        'seeds_included': [42] + args.seeds, 'new_seed_runs': args.seeds,
        'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr,
        'threshold': args.threshold, 'fpr_limit': args.fpr_limit,
        'pretrained_weight_sha256_conv1': weight_hash,
        'train_size': len(pairs_train), 'val_size': len(pairs_val),
        'official_test_accessed': False,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nFINISHED:', args.output)
    print(f'Mean CLAHE-RGB: FN={diff_fn:+.3f}, FP={diff_fp:+.3f}, Dice={diff_dice:+.4f}')
    print('Upload paired_comparison.csv and report.txt. Official TEST not accessed.')


if __name__ == '__main__':
    main()
