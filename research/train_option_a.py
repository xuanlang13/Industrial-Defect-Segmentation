"""Controlled experiment A0 vs A1 for KolektorSDD2.

Dependencies: train_unet_baseline.py from the same project directory, the
original baseline checkpoint and the TRAIN-only diagnostic CSV.

A0: finetune the saved baseline U-Net checkpoint with a lower LR.
A1: same finetuning protocol + harder-example sampling + photometric augmentation.
Both use the identical saved train/validation filename splits. Official test
is never read. The validation set is never used for hard-sample selection.

Example on Windows CMD:
    python train_option_a.py --data KolektorSDD2 --checkpoint outputs\baseline\best.pt --hard-csv outputs\baseline\train_val_comparison\train\train_defects.csv
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from train_unet_baseline import DefectDataset, UNet, discover_pairs, loss_fn


class PhotometricDefectDataset(Dataset):
    """Apply the same label-independent photometric distribution to all images.

    Normal and defective images are equally eligible for transformations, so
    augmentation itself cannot become an easy proxy for the positive class.
    """
    def __init__(self, pairs):
        self.base = DefectDataset(pairs, augment=True)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, mask, label = self.base[index]
        if random.random() < 0.75:
            # gamma < 1 brightens darker details, > 1 suppresses them
            gamma = random.uniform(0.70, 1.45)
            gain = random.uniform(0.72, 1.28)
            contrast = random.uniform(0.72, 1.28)
            x = x.pow(gamma) * gain
            mean = x.mean(dim=(1, 2), keepdim=True)
            x = ((x - mean) * contrast + mean).clamp(0, 1)
        return x, mask, label


def read_train_only_hard_names(path: Path, permitted: set[str]) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Train-only diagnostic CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        needed = {"name", "split", "status"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Hard-sample CSV must contain {sorted(needed)}")
        rows = list(reader)
    if any(row["split"].strip().lower() != "train" for row in rows):
        raise ValueError("CSV contains non-training samples; abort to prevent data leakage")
    names = {row["name"] for row in rows}
    if not names.issubset(permitted):
        raise ValueError("CSV contains images outside checkpoint's training split")
    hard_names = {row["name"] for row in rows if row["status"].strip().upper() == "FN"}
    if not hard_names:
        raise ValueError("No missed training examples found in diagnostic CSV")
    return hard_names


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_train_loader(pairs, hard_names: set[str], mode: str, batch_size: int, seed: int):
    labels = [p[2] for p in pairs]
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both defect and normal training images are required")
    # Preserve the original baseline sampling ratio of approximately 40% positives.
    # A1 redistributes weight *within* the positives to emphasize missed cases.
    pos_factors = [3.0 if mode == "A1" and p[0].name in hard_names else 1.0 for p in pairs]
    total_pos_factor = sum(f for f, p in zip(pos_factors, pairs) if p[2])
    weights = [0.4 * f / total_pos_factor if p[2] else 0.6 / n_neg
               for f, p in zip(pos_factors, pairs)]
    generator = torch.Generator().manual_seed(seed + 100)
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                    num_samples=len(pairs), replacement=True, generator=generator)
    dataset = (PhotometricDefectDataset(pairs) if mode == "A1"
               else DefectDataset(pairs, augment=True))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=0, pin_memory=True)


@torch.inference_mode()
def evaluate(model, loader, device, threshold: float):
    model.eval()
    tp = tn = fp = fn = 0
    gt_positive_pixels = pred_positive_pixels = overlap = union = 0
    for x, mask, label in loader:
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(x.to(device, non_blocking=True))
        prediction = torch.sigmoid(logits.float()) >= threshold
        gt = mask.to(device, non_blocking=True) > 0.5
        pred_image = prediction.flatten(start_dim=1).any(dim=1).cpu().numpy()
        gt_image = label.numpy().astype(bool)
        tp += int(np.logical_and(pred_image, gt_image).sum())
        fp += int(np.logical_and(pred_image, ~gt_image).sum())
        tn += int(np.logical_and(~pred_image, ~gt_image).sum())
        fn += int(np.logical_and(~pred_image, gt_image).sum())
        overlap += int((prediction & gt).sum().item())
        union += int((prediction | gt).sum().item())
        gt_positive_pixels += int(gt.sum().item())
        pred_positive_pixels += int(prediction.sum().item())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    dice = 2 * overlap / max(gt_positive_pixels + pred_positive_pixels, 1)
    iou = overlap / max(union, 1)
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=recall, fnr=1-recall,
                fpr=fpr, dice=dice, iou=iou)


def candidate_key(metrics, fpr_limit):
    # First respect low false-positive rate; among feasible candidates prefer
    # greater recall, then lower FPR, then segmentation Dice.
    feasible = metrics['fpr'] <= fpr_limit + 1e-12
    return (int(feasible), metrics['recall'] if feasible else -metrics['fpr'],
            -metrics['fpr'] if feasible else metrics['recall'], metrics['dice'])


def run_mode(mode, pairs_train, pairs_val, initial_state, hard_names, args, device):
    set_seed(args.seed)
    train_loader = make_train_loader(pairs_train, hard_names, mode, args.batch_size, args.seed)
    validation_loader = DataLoader(DefectDataset(pairs_val), batch_size=args.batch_size,
                                   shuffle=False, num_workers=0, pin_memory=True)
    train_eval_loader = DataLoader(DefectDataset(pairs_train), batch_size=args.batch_size,
                                   shuffle=False, num_workers=0, pin_memory=True)

    model = UNet(base=16).to(device)
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                           T_max=args.epochs,
                                                           eta_min=args.lr * 0.10)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    out_dir = args.output / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    history_file = out_dir / "history.csv"
    columns = ['epoch', 'train_loss', 'lr', 'recall', 'fnr', 'fpr', 'dice', 'iou',
               'tp', 'fn', 'fp', 'tn']
    best_key = None
    best_epoch = None
    best_metrics = None

    print(f"\n[{mode}] Starting from the SAME baseline checkpoint; {args.epochs} epochs, lr={args.lr:g}", flush=True)
    with history_file.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            sizes = []
            lr = optimizer.param_groups[0]['lr']
            for x, mask, _ in train_loader:
                x = x.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=True):
                    loss = loss_fn(model(x), mask)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.item()) * x.size(0))
                sizes.append(x.size(0))
            scheduler.step()
            metrics = evaluate(model, validation_loader, device, args.threshold)
            writer.writerow(dict(epoch=epoch, train_loss=sum(losses) / sum(sizes), lr=lr, **metrics))
            file.flush()
            print(f"[{mode}] {epoch:02d}/{args.epochs} | loss={sum(losses)/sum(sizes):.4f} "
                  f"| Recall={metrics['recall']:.3%} FNR={metrics['fnr']:.3%} "
                  f"FPR={metrics['fpr']:.3%} Dice={metrics['dice']:.3f} "
                  f"| FN={metrics['fn']} FP={metrics['fp']}", flush=True)
            k = candidate_key(metrics, args.fpr_limit)
            if best_key is None or k > best_key:
                best_key, best_epoch, best_metrics = k, epoch, metrics
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "val_metrics": metrics, "seed": args.seed,
                            "threshold": args.threshold,
                            "train_names": [p[0].name for p in pairs_train],
                            "val_names": [p[0].name for p in pairs_val],
                            "mode": mode,
                            "origin_checkpoint": str(args.checkpoint),
                            "training_config": {"epochs":args.epochs, "lr":args.lr,
                                                "batch_size":args.batch_size,
                                                "fpr_limit": args.fpr_limit,
                                                "hard_positive_weight":3.0 if mode=='A1' else 1.0}},
                           out_dir / 'best.pt')

    ckpt = torch.load(out_dir / "best.pt", map_location='cpu')
    model.load_state_dict(ckpt['model'], strict=True)
    train_metrics = evaluate(model, train_eval_loader, device, args.threshold)
    val_metrics = evaluate(model, validation_loader, device, args.threshold)
    print(f"\n[{mode}] BEST EPOCH={best_epoch}, constraint FPR<={args.fpr_limit:.1%} "
          f"{'met' if val_metrics['fpr'] <= args.fpr_limit else 'NOT MET'}")
    for split, m in (("TRAIN", train_metrics), ("VAL", val_metrics)):
        print(f"[{mode}] {split}: Recall={m['recall']:.3%} FNR={m['fnr']:.3%} "
              f"FPR={m['fpr']:.3%} Dice={m['dice']:.3f} | FN={m['fn']} FP={m['fp']}")
    return {"mode": mode, "best_epoch": best_epoch,
            "best_val": val_metrics, "best_train": train_metrics,
            "checkpoint": str(out_dir / 'best.pt')}


def main():
    parser = argparse.ArgumentParser(description="Controlled training option A: continuation vs targeted optimization.")
    parser.add_argument('--data', type=Path, default=Path('KolektorSDD2'))
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/baseline/best.pt'))
    parser.add_argument('--hard-csv', type=Path,
                        default=Path('outputs/baseline/train_val_comparison/train/train_defects.csv'))
    parser.add_argument('--output', type=Path, default=Path('outputs/option_a'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--threshold', type=float, default=0.20)
    parser.add_argument('--fpr-limit', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not (0 < args.threshold < 1) or not (0 <= args.fpr_limit <= 1):
        parser.error('Invalid training hyperparameters')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the current Python environment')
    device = torch.device('cuda')
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if not all(x in checkpoint for x in ('model','train_names','val_names')):
        raise ValueError('Baseline checkpoint must include model, train_names, val_names')
    by_name = {p[0].name: p for p in discover_pairs(args.data)}
    train_names = list(checkpoint['train_names'])
    val_names = list(checkpoint['val_names'])
    if set(train_names) & set(val_names):
        raise ValueError('Train/validation leakage detected')
    if set(train_names + val_names) - set(by_name):
        raise ValueError('Some checkpoint files are missing from the supplied dataset')
    pairs_train = [by_name[name] for name in train_names]
    pairs_val = [by_name[name] for name in val_names]
    hard_names = read_train_only_hard_names(args.hard_csv, set(train_names))
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Train: {len(pairs_train)}, defects={sum(p[2] for p in pairs_train)} | "
          f"Validation: {len(pairs_val)}, defects={sum(p[2] for p in pairs_val)}")
    print(f"Hard TRAIN positive samples from prior diagnosis: {len(hard_names)} (A1 weights x3)")
    print("A0 = lower-LR continuation with original augmentation/sampling")
    print("A1 = same continuation + TRAIN-only hard mining + photometric augmentation")
    print("Official TEST split is not accessed. The original baseline checkpoint is not modified.")
    results = []
    for mode in ('A0', 'A1'):
        results.append(run_mode(mode, pairs_train, pairs_val, checkpoint['model'], hard_names, args, device))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as file:
        fields = ['mode', 'best_epoch', 'train_recall', 'train_fnr', 'train_fpr',
                  'train_fn', 'train_fp', 'val_recall', 'val_fnr', 'val_fpr',
                  'val_fn', 'val_fp', 'val_dice', 'checkpoint']
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            tr, va = result['best_train'], result['best_val']
            writer.writerow(dict(mode=result['mode'], best_epoch=result['best_epoch'],
                                 train_recall=tr['recall'], train_fnr=tr['fnr'],
                                 train_fpr=tr['fpr'], train_fn=tr['fn'], train_fp=tr['fp'],
                                 val_recall=va['recall'], val_fnr=va['fnr'],
                                 val_fpr=va['fpr'], val_fn=va['fn'], val_fp=va['fp'],
                                 val_dice=va['dice'], checkpoint=result['checkpoint']))
    print(f"\nRESULTS: {args.output / 'summary.csv'}")
    print('NOTE: Validation-driven model selection is exploratory; evaluate the official test only after locking strategy.')


if __name__ == '__main__':
    main()
