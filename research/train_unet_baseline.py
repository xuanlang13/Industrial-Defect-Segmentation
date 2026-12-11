"""KolektorSDD2 U-Net baseline.

Input: --data path containing train/ and test/.
Output: outputs/baseline/best.pt and outputs/baseline/history.csv.
Validation: stratified 20% split of official train. The official test split is untouched.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


def read_cv(path: Path, flags: int) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def discover_pairs(data_root: Path):
    train = data_root / "train"
    if not train.is_dir():
        raise FileNotFoundError(f"Dataset train directory missing: {train}")
    pairs = []
    for image_path in sorted(train.glob("*.png")):
        # Numeric names only: automatically ignore '(copy)' and GT files.
        if not re.fullmatch(r"\d+", image_path.stem):
            continue
        mask_path = train / (image_path.stem + "_GT.png")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing GT for {image_path.name}")
        gt = read_cv(mask_path, cv2.IMREAD_GRAYSCALE)
        label = int(np.any(gt > 0))
        pairs.append((image_path, mask_path, label))
    if not pairs:
        raise RuntimeError("No image/mask pairs found")
    return pairs


def letterbox(image: np.ndarray, mask: np.ndarray, target_h=640, target_w=256):
    h, w = image.shape[:2]
    scale = min(1.0, target_h / h, target_w / w)
    if scale < 1:
        new_w, new_h = round(w * scale), round(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        h, w = new_h, new_w
    top, left = (target_h - h) // 2, (target_w - w) // 2
    bottom, right = target_h - h - top, target_w - w - left
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    mask = cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return image, mask


class DefectDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        image_path, mask_path, label = self.pairs[i]
        image = read_cv(image_path, cv2.IMREAD_COLOR)
        mask = read_cv(mask_path, cv2.IMREAD_GRAYSCALE)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask mismatch: {image_path}")
        image, mask = letterbox(image, mask)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = (mask > 0).astype(np.float32)
        if self.augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)
            if random.random() < 0.5:
                image = cv2.flip(image, 0)
                mask = cv2.flip(mask, 0)
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(mask[None, :, :])).float()
        return x, y, torch.tensor(label, dtype=torch.long)


class DoubleConv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.ops = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.ops(x)


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.down1 = DoubleConv(3, base)
        self.down2 = DoubleConv(base, base * 2)
        self.down3 = DoubleConv(base * 2, base * 4)
        self.down4 = DoubleConv(base * 4, base * 8)
        self.mid = DoubleConv(base * 8, base * 16)
        self.pool = nn.MaxPool2d(2)
        self.up4 = DoubleConv(base * 24, base * 8)
        self.up3 = DoubleConv(base * 12, base * 4)
        self.up2 = DoubleConv(base * 6, base * 2)
        self.up1 = DoubleConv(base * 3, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(self.pool(a))
        c = self.down3(self.pool(b))
        d = self.down4(self.pool(c))
        z = self.mid(self.pool(d))
        for skip, block in ((d, self.up4), (c, self.up3), (b, self.up2), (a, self.up1)):
            z = nn.functional.interpolate(z, size=skip.shape[2:], mode="bilinear", align_corners=False)
            z = block(torch.cat((skip, z), dim=1))
        return self.head(z)


def loss_fn(logits, targets):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2 * intersection + 1.0) / (denom + 1.0)).mean()
    return bce + dice_loss


def validate(model, loader, device):
    model.eval()
    tp_img = fp_img = tn_img = fn_img = 0
    pixel_intersection = pixel_union = pixel_pred = pixel_true = 0.0
    with torch.inference_mode():
        for x, mask, labels in loader:
            x = x.to(device)
            mask = mask.to(device)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(x)
            pred = torch.sigmoid(logits.float()) >= 0.5
            gt = mask > 0.5
            pred_img = pred.flatten(start_dim=1).any(dim=1).cpu().numpy().astype(bool)
            gt_img = labels.numpy().astype(bool)
            tp_img += int(np.logical_and(pred_img, gt_img).sum())
            fp_img += int(np.logical_and(pred_img, ~gt_img).sum())
            tn_img += int(np.logical_and(~pred_img, ~gt_img).sum())
            fn_img += int(np.logical_and(~pred_img, gt_img).sum())
            pixel_intersection += int(torch.logical_and(pred, gt).sum())
            pixel_union += int(torch.logical_or(pred, gt).sum())
            pixel_pred += int(pred.sum())
            pixel_true += int(gt.sum())
    recall = tp_img / max(tp_img + fn_img, 1)
    fpr = fp_img / max(fp_img + tn_img, 1)
    iou = pixel_intersection / max(pixel_union, 1)
    dice = 2 * pixel_intersection / max(pixel_pred + pixel_true, 1)
    return dict(recall=recall, fnr=1-recall, fpr=fpr, iou=iou, dice=dice,
                tp=tp_img, fp=fp_img, tn=tn_img, fn=fn_img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("KolektorSDD2"))
    ap.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA unavailable; stop instead of training very slowly on CPU")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    pairs = discover_pairs(args.data)
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=0.2, random_state=args.seed,
        stratify=[p[2] for p in pairs]
    )
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Train: {len(train_pairs)}, defects: {sum(p[2] for p in train_pairs)}")
    print(f"Validation: {len(val_pairs)}, defects: {sum(p[2] for p in val_pairs)}")
    print("Official test split is NOT used.", flush=True)

    # Approx. 40% defect samples in each training epoch, without changing the validation distribution.
    labels = [p[2] for p in train_pairs]
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    weights = torch.tensor([0.4 / n_pos if label else 0.6 / n_neg for label in labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)
    train_loader = DataLoader(DefectDataset(train_pairs, augment=True), batch_size=args.batch_size,
                              sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(DefectDataset(val_pairs), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    args.output.mkdir(parents=True, exist_ok=True)
    model = UNet(base=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best_dice = -1.0
    history_path = args.output / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "loss", "recall", "fnr", "fpr", "iou", "dice", "tp", "fp", "tn", "fn"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for x, y, _ in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=True):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item()) * x.shape[0]
            metrics = validate(model, val_loader, device)
            row = dict(epoch=epoch, loss=total_loss / len(train_pairs), **metrics)
            writer.writerow(row)
            file.flush()
            print(f"Epoch {epoch:02d}/{args.epochs} | loss {row['loss']:.4f} | "
                  f"Val Recall {row['recall']:.3f} | FNR {row['fnr']:.3f} | "
                  f"FPR {row['fpr']:.3f} | IoU {row['iou']:.3f} | Dice {row['dice']:.3f}", flush=True)
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_metrics": metrics,
                            "seed": args.seed, "image_shape": [640, 256], "threshold": 0.5,
                            "train_names": [p[0].name for p in train_pairs],
                            "val_names": [p[0].name for p in val_pairs]}, args.output / "best.pt")
    print(f"Best model: {args.output / 'best.pt'}")
    print(f"Training history: {history_path}")
    print("NOTE: Val FNR/FPR use any predicted pixel >=0.5 as NG; postprocessing not yet added.")


if __name__ == "__main__":
    main()
