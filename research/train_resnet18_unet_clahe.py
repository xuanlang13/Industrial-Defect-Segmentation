"""Controlled ResNet18-UNet experiment on KolektorSDD2 (TRAIN/VAL ONLY).

Windows CMD, in the existing project directory:
  python train_resnet18_unet_clahe.py --data KolektorSDD2 --epochs 20 --batch-size 4

Required local project scripts:
  train_unet_baseline.py, train_option_a.py, train_option_b1.py

Arms (identical architecture/optimization; only encoder initialization differs):
  R18_random       : randomly initialized ResNet-18 encoder
  R18_imagenet     : ImageNet-1K pretrained ResNet-18 encoder
Existing B1 checkpoint is evaluated as the reference without retraining.

The official TEST folder is NEVER accessed. The input preprocessing is exactly
RGBCLAHEDataset from train_option_b1.py; the encoder additionally performs
ImageNet RGB normalization internally (and standardizes CLAHE to [-2, 2]).
No pretrained fallback to random is allowed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from train_unet_baseline import DoubleConv, discover_pairs, loss_fn
from train_option_a import candidate_key, evaluate, set_seed
from train_option_b1 import RGBCLAHEDataset, UNetRGBCLAHE, evaluate_cases


class ResNet18UNetCLAHE(nn.Module):
    """ResNet18 encoder + five-stage UNet decoder, fixed 4-channel input.

    Internally ImageNet-normalize RGB to preserve pretrained feature scale.
    Fourth channel starts with ZERO conv1 weights when pretrained.
    """
    def __init__(self, resnet):
        super().__init__()
        original = resnet.conv1
        stem = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            if getattr(resnet, '_pretrained_encoder', False):
                stem.weight.zero_()
                stem.weight[:, :3].copy_(original.weight)
            else:
                nn.init.kaiming_normal_(stem.weight, mode='fan_out', nonlinearity='relu')
        self.stem = stem
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.highres = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True)
        )
        self.up3 = DoubleConv(512 + 256, 192)
        self.up2 = DoubleConv(192 + 128, 128)
        self.up1 = DoubleConv(128 + 64, 64)
        self.up0 = DoubleConv(64 + 64, 48)
        self.up_final = DoubleConv(48 + 16, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.register_buffer('_rgb_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('_rgb_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 4:
            raise ValueError('Expected N x 4 x H x W (RGB + CLAHE) input')
        rgb = (image[:, :3] - self._rgb_mean) / self._rgb_std
        clahe = (image[:, 3:4] - 0.5) / 0.25
        x = torch.cat((rgb, clahe), dim=1)
        fine = self.highres(x)            # H
        x0 = self.relu(self.bn1(self.stem(x)))  # H/2
        x1 = self.layer1(self.maxpool(x0))      # H/4
        x2 = self.layer2(x1)                    # H/8
        x3 = self.layer3(x2)                    # H/16
        x4 = self.layer4(x3)                    # H/32
        z = x4
        for skip, decoder in (
            (x3, self.up3), (x2, self.up2), (x1, self.up1),
            (x0, self.up0), (fine, self.up_final)
        ):
            z = F.interpolate(z, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            z = decoder(torch.cat((z, skip), dim=1))
        return self.head(z)


def new_resnet18(pretrained: bool, weights_file: Path | None):
    try:
        from torchvision.models import resnet18, ResNet18_Weights
    except Exception as exc:
        raise RuntimeError(
            'torchvision import failed. Install a torchvision version matching your '
            'existing torch installation; do NOT reinstall torch blindly. '
            f'Original exception: {exc}'
        ) from exc

    if not pretrained:
        backbone = resnet18(weights=None)
        backbone._pretrained_encoder = False
        return backbone, 'random_init', None

    weight_id = 'ResNet18_Weights.IMAGENET1K_V1'
    if weights_file is not None:
        if not weights_file.is_file():
            raise FileNotFoundError(f'--weights-file does not exist: {weights_file}')
        state = torch.load(weights_file, map_location='cpu')
        if not isinstance(state, dict) or 'conv1.weight' not in state:
            raise ValueError('Pretrained file is not torchvision ResNet18 state_dict')
        backbone = resnet18(weights=None)
        backbone.load_state_dict(state, strict=True)
        weight_id = f'local:{weights_file}'
    else:
        try:
            # Uses official torchvision cache; downloads ONCE if not yet cached.
            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        except Exception as exc:
            url = ResNet18_Weights.IMAGENET1K_V1.url
            raise RuntimeError(
                'Could not obtain ImageNet pretrained ResNet18 weights. '
                'Download the official weight file manually and add '
                '--weights-file path\\to\\resnet18-f37072fd.pth .\n'
                f'Official URL: {url}\nOriginal error: {exc}'
            ) from exc
    backbone._pretrained_encoder = True
    sha = hashlib.sha256(backbone.conv1.weight.detach().cpu().numpy().tobytes()).hexdigest()
    return backbone, weight_id, sha


def build_loaders(train_pairs, val_pairs, batch_size, seed, clip, tiles):
    labels = [pair[2] for pair in train_pairs]
    positives, negatives = sum(labels), len(labels) - sum(labels)
    if positives == 0 or negatives == 0:
        raise ValueError('Training split must have both positive and negative images')
    weights = [0.4 / positives if label else 0.6 / negatives for label in labels]
    sampler = WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double), num_samples=len(labels),
        replacement=True, generator=torch.Generator().manual_seed(seed + 100)
    )
    train_loader = DataLoader(
        RGBCLAHEDataset(train_pairs, augment=True, clip_limit=clip, tile_size=tiles),
        batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True
    )
    train_eval = DataLoader(
        RGBCLAHEDataset(train_pairs, clip_limit=clip, tile_size=tiles),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    val_eval = DataLoader(
        RGBCLAHEDataset(val_pairs, clip_limit=clip, tile_size=tiles),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    return train_loader, train_eval, val_eval


def make_case_rows(model, pairs, device, args):
    return evaluate_cases(
        model, pairs, RGBCLAHEDataset(pairs, clip_limit=args.clahe_clip,
                                     tile_size=args.clahe_tiles),
        device, args.threshold, args.batch_size
    )


def train_arm(mode, backbone, init_source, conv_hash, pairs_train, pairs_val, args, device):
    set_seed(args.seed)  # equal shuffle/flip/decoder init randomness protocol per arm
    train_loader, train_eval, val_eval = build_loaders(
        pairs_train, pairs_val, args.batch_size, args.seed, args.clahe_clip, args.clahe_tiles
    )
    model = ResNet18UNetCLAHE(backbone).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    target = args.output / mode
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / 'best.pt'
    fields = ['epoch', 'train_loss', 'lr', 'recall', 'fnr', 'fpr', 'dice', 'iou',
              'tp', 'fn', 'fp', 'tn']
    best_key, best_epoch = None, None
    print(f'\n[{mode}] {args.epochs} epochs, init={init_source}, lr={args.lr:g}', flush=True)
    with (target / 'history.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            count = 0
            lr_now = optimizer.param_groups[0]['lr']
            for images, targets, _ in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                    loss = loss_fn(model(images), targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.item()) * images.shape[0]
                count += images.shape[0]
            scheduler.step()
            val = evaluate(model, val_eval, device, args.threshold)
            writer.writerow(dict(epoch=epoch, train_loss=loss_sum / count, lr=lr_now, **val))
            file.flush()
            print(f'[{mode}] {epoch:02d}/{args.epochs} loss={loss_sum/count:.4f} '
                  f'FN={val["fn"]} FP={val["fp"]} FNR={val["fnr"]:.2%} '
                  f'FPR={val["fpr"]:.2%} Dice={val["dice"]:.4f}', flush=True)
            score = candidate_key(val, args.fpr_limit)
            if best_key is None or score > best_key:
                best_key, best_epoch = score, epoch
                torch.save({
                    'model': model.state_dict(),
                    'model_architecture': 'ResNet18UNetCLAHE_v1',
                    'mode': mode, 'epoch': epoch, 'val_metrics': val,
                    'seed': args.seed, 'threshold': args.threshold,
                    'train_names': [pair[0].name for pair in pairs_train],
                    'val_names': [pair[0].name for pair in pairs_val],
                    'encoder_pretrained': mode == 'R18_imagenet',
                    'encoder_weights_source': init_source,
                    'encoder_conv1_sha256': conv_hash,
                    'training_config': {
                        'epochs': args.epochs, 'batch_size': args.batch_size,
                        'lr': args.lr, 'fpr_limit': args.fpr_limit,
                        'clahe_clip_limit': args.clahe_clip,
                        'clahe_tile_grid': args.clahe_tiles,
                        'input_channels': 4, 'input_rgb_imagenet_normalized': True,
                        'clahe_standardization': '(value/255-0.5)/0.25',
                        'loss': 'BCE+Dice', 'sampling_positive_proportion': 0.4,
                        'train_augmentation': 'horizontal and vertical flips',
                    }
                }, checkpoint)
    selected = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(selected['model'], strict=True)
    train_m = evaluate(model, train_eval, device, args.threshold)
    val_m = evaluate(model, val_eval, device, args.threshold)
    print(f'[{mode}] selected epoch {best_epoch}: TRAIN FN={train_m["fn"]} '
          f'FP={train_m["fp"]}, VAL FN={val_m["fn"]} FP={val_m["fp"]} '
          f'Dice={val_m["dice"]:.4f}', flush=True)
    model.zero_grad(set_to_none=True)
    model.cpu()  # release GPU memory before training the second arm
    torch.cuda.empty_cache()
    return model, selected, train_m, val_m


def validate_reference(baseline_ckpt, b1_ckpt, args, all_pairs):
    for ckpt, name in ((baseline_ckpt, 'baseline'), (b1_ckpt, 'B1')):
        for key in ('model', 'train_names', 'val_names'):
            if key not in ckpt:
                raise ValueError(f'{name} checkpoint missing {key}')
    if b1_ckpt.get('mode') != 'B1':
        raise ValueError('Expected original B1 checkpoint from train_option_b1.py')
    if baseline_ckpt['train_names'] != b1_ckpt['train_names'] or baseline_ckpt['val_names'] != b1_ckpt['val_names']:
        raise ValueError('B1/base checkpoint train-val split mismatch')
    train_names = list(b1_ckpt['train_names'])
    val_names = list(b1_ckpt['val_names'])
    if len(train_names) != len(set(train_names)) or len(val_names) != len(set(val_names)):
        raise ValueError('Duplicate filenames in checkpoint split')
    if set(train_names) & set(val_names):
        raise ValueError('Train/validation overlap')
    if set(train_names + val_names) != set(all_pairs):
        raise ValueError('Dataset train filenames do not match B1 split')
    config = b1_ckpt.get('training_config', {})
    if config.get('input_channels') != 4:
        raise ValueError('B1 input channels must be 4')
    if abs(config.get('clahe_clip_limit', -1) - args.clahe_clip) > 1e-9:
        raise ValueError('CLAHE clip does not match B1')
    if config.get('clahe_tile_grid') != args.clahe_tiles:
        raise ValueError('CLAHE tile grid does not match B1')
    if abs(b1_ckpt.get('threshold', -1) - args.threshold) > 1e-9:
        raise ValueError('Threshold must match B1 for fixed-threshold comparison')
    return train_names, val_names


def case_comparison(outdir, cases, names, modes):
    rows = []
    rescued, lost, persistent = [], [], []
    for name in sorted(names):
        refs = {m: cases[m][name] for m in modes}
        if not refs['B1']['gt_positive']:
            continue
        b = refs['B1']['overlaps_gt']
        p = refs['R18_imagenet']['overlaps_gt']
        if not b and p:
            rescued.append(name)
        elif b and not p:
            lost.append(name)
        elif not b and not p:
            persistent.append(name)
        row = {'name': name, 'gt_pixels': refs['B1']['gt_pixels']}
        for mode in modes:
            c = refs[mode]
            row.update({f'{mode}_detected': int(c['detected']),
                        f'{mode}_overlaps_gt': int(c['overlaps_gt']),
                        f'{mode}_dice': c['dice'],
                        f'{mode}_max_prob': c['max_prob'],
                        f'{mode}_gt_max_prob': c['gt_max_prob']})
        rows.append(row)
    fields = list(rows[0]) if rows else []
    if fields:
        with outdir.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rescued, lost, persistent


def main():
    ap = argparse.ArgumentParser(description='ResNet18 U-Net pretrained-vs-random vs B1')
    ap.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    ap.add_argument('--baseline', type=Path, default=Path('outputs/baseline/best.pt'))
    ap.add_argument('--reference', type=Path, default=Path('outputs/option_b/B1/best.pt'))
    ap.add_argument('--output', type=Path, default=Path('outputs/option_b/ResNet18_study'))
    ap.add_argument('--weights-file', type=Path, default=None,
                    help='Optional local official torchvision ResNet18 .pth, for offline use')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--threshold', type=float, default=0.20)
    ap.add_argument('--fpr-limit', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--clahe-clip', type=float, default=2.0)
    ap.add_argument('--clahe-tiles', type=int, default=8)
    args = ap.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or
        args.clahe_clip <= 0 or args.clahe_tiles < 1 or
        not (0 < args.threshold < 1) or not (0 <= args.fpr_limit <= 1)):
        ap.error('Invalid hyperparameters')
    if args.seed != 42 or abs(args.threshold - 0.20) > 1e-9:
        ap.error('Use seed=42 and threshold=0.20 for this matched comparison')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for real training; no CPU fallback')
    device = torch.device('cuda')
    baseline = torch.load(args.baseline, map_location='cpu')
    b1 = torch.load(args.reference, map_location='cpu')
    all_pairs = {pair[0].name: pair for pair in discover_pairs(args.data)}
    train_names, val_names = validate_reference(baseline, b1, args, all_pairs)
    pairs_train = [all_pairs[n] for n in train_names]
    pairs_val = [all_pairs[n] for n in val_names]
    args.output.mkdir(parents=True, exist_ok=True)

    print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'TRAIN {len(pairs_train)} ({sum(p[2] for p in pairs_train)} defective), '
          f'VAL {len(pairs_val)} ({sum(p[2] for p in pairs_val)} defective)', flush=True)
    print('Official TEST never accessed. B1 original checkpoint unchanged.', flush=True)
    # Load pretrained FIRST: if internet/cache/weights-file fails, do not waste a random run.
    set_seed(args.seed)
    pretrained_backbone, source, conv_hash = new_resnet18(True, args.weights_file)
    set_seed(args.seed)
    random_backbone, _, _ = new_resnet18(False, None)
    models = {}
    summary = {}
    for mode, backbone, init, sha in (
        ('R18_random', random_backbone, 'random_init', None),
        ('R18_imagenet', pretrained_backbone, source, conv_hash),
    ):
        model, best, train_m, val_m = train_arm(
            mode, backbone, init, sha, pairs_train, pairs_val, args, device
        )
        models[mode] = model
        summary[mode] = (best, train_m, val_m)

    # B1 reference is always evaluated with its own original preprocessing/model.
    b1_model = UNetRGBCLAHE(base=16).to(device)
    b1_model.load_state_dict(b1['model'], strict=True)
    _, b1_train_loader, b1_val_loader = build_loaders(
        pairs_train, pairs_val, args.batch_size, args.seed, args.clahe_clip, args.clahe_tiles
    )
    b1_train_m = evaluate(b1_model, b1_train_loader, device, args.threshold)
    b1_val_m = evaluate(b1_model, b1_val_loader, device, args.threshold)
    expected = b1.get('val_metrics', {})
    if 'fn' in expected and ('fp' in expected) and (
        expected['fn'] != b1_val_m['fn'] or expected['fp'] != b1_val_m['fp']
    ):
        raise RuntimeError('B1 evaluation mismatch: check preprocessing/split before comparison')
    summary['B1'] = (b1, b1_train_m, b1_val_m)
    b1_model.cpu()
    b1_model.zero_grad(set_to_none=True)
    models['B1'] = b1_model
    torch.cuda.empty_cache()

    names_by_split = {'train': train_names, 'validation': val_names}
    mode_order = ('B1', 'R18_random', 'R18_imagenet')
    reports = []
    cached_cases = {}
    for split, pairs in (('train', pairs_train), ('validation', pairs_val)):
        cases = {}
        for mode in mode_order:
            model = models[mode].to(device)
            cases[mode] = make_case_rows(model, pairs, device, args)
            model.cpu()
            torch.cuda.empty_cache()
        cached_cases[split] = cases
        rescued, lost, persistent = case_comparison(
            args.output / f'{split}_defects.csv', cases,
            names_by_split[split], mode_order
        )
        reports.append(f'{split.upper()} B1 vs R18_imagenet (GT-located): '
                       f'newly_located={len(rescued)}, newly_missed={len(lost)}, '
                       f'both_missed={len(persistent)}')
        for tag, values in (('newly_located', rescued), ('newly_missed', lost),
                            ('both_missed', persistent)):
            reports.append(f'  {tag} ({len(values)}): '
                           + (', '.join(values) if values else '(none)'))

    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['mode', 'best_epoch', 'pretrained_encoder', 'train_fn', 'train_fp',
                  'train_fnr', 'train_fpr', 'train_dice', 'val_fn', 'val_fp',
                  'val_fnr', 'val_fpr', 'val_dice', 'val_located_fn', 'checkpoint']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode in mode_order:
            ckpt, train_m, val_m = summary[mode]
            if mode == 'B1':
                path = str(args.reference)
            else:
                path = str(args.output / mode / 'best.pt')
            writer.writerow(dict(
                mode=mode, best_epoch=ckpt['epoch'],
                pretrained_encoder=('yes' if mode == 'R18_imagenet' else 'no'),
                train_fn=train_m['fn'], train_fp=train_m['fp'],
                train_fnr=train_m['fnr'], train_fpr=train_m['fpr'],
                train_dice=train_m['dice'], val_fn=val_m['fn'], val_fp=val_m['fp'],
                val_fnr=val_m['fnr'], val_fpr=val_m['fpr'],
                val_dice=val_m['dice'],
                val_located_fn=(sum(
                    not item['overlaps_gt'] for item in
                    cached_cases['validation'][mode].values() if item['gt_positive']
                )), checkpoint=path
            ))

    with (args.output / 'report.txt').open('w', encoding='utf-8') as f:
        f.write('ResNet18-UNet: random encoder vs ImageNet-1K encoder vs B1\n')
        f.write('Same train/validation filename split; official TEST not accessed.\n')
        f.write('ResNet18 decoder differs from B1; architecture and initialization changes '
                'cannot be isolated by B1-vs-R18_imagenet alone.\n')
        f.write('R18_random vs R18_imagenet isolates encoder pretraining in same architecture.\n')
        f.write(f'ImageNet encoder source: {source}; conv1 sha256: {conv_hash}\n')
        f.write('Image-level TP = any predicted pixel; GT-located TP = overlap with annotation.\n')
        f.write('Validation used for checkpoint selection; metrics are exploratory.\n')
        for mode in mode_order:
            _, train_m, val_m = summary[mode]
            f.write(f'{mode}: TRAIN FN={train_m["fn"]} FP={train_m["fp"]}, '
                    f'VAL FN={val_m["fn"]} FP={val_m["fp"]} '
                    f'FNR={val_m["fnr"]:.3%} FPR={val_m["fpr"]:.3%} '
                    f'Dice={val_m["dice"]:.4f}\n')
        f.write('\n'.join(reports) + '\n')
        f.write('Official TEST untouched.\n')
    with (args.output / 'experiment_config.json').open('w', encoding='utf-8') as f:
        json.dump({
            'architecture': 'ResNet18UNetCLAHE_v1',
            'seed': args.seed, 'epochs': args.epochs, 'batch_size': args.batch_size,
            'lr': args.lr, 'threshold': args.threshold, 'fpr_limit': args.fpr_limit,
            'image_shape': [640, 256], 'clahe_clip': args.clahe_clip,
            'clahe_tiles': args.clahe_tiles, 'pretrained_source': source,
            'official_test_accessed': False,
            'arms': list(mode_order)
        }, f, indent=2, ensure_ascii=False)
    print('\nFinished. Results:', args.output, flush=True)
    for mode in mode_order:
        _, _, val = summary[mode]
        print(f'  {mode}: FN={val["fn"]} FP={val["fp"]} '
              f'FPR={val["fpr"]:.2%} Dice={val["dice"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
