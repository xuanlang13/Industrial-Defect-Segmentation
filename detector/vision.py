"""Image preparation and visual export; behavior matches frozen v2."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import torch
from .config import FROZEN_THRESHOLD, TARGET_H, TARGET_W

def read_bgr(path: Path) -> np.ndarray:
    """Unicode-safe OpenCV read on Windows; preserve BGR convention."""
    encoded = np.fromfile(str(path), dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError('empty image file')
    img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('image cannot be decoded as BGR')
    return img

def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('OpenCV could not encode PNG: ' + str(path))
    buffer.tofile(str(path))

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

def preprocess(bgr: np.ndarray) -> tuple[torch.Tensor, tuple[int, int, int, int, int, int]]:
    """Match DefectDataset's 640x256 letterbox, BGR->RGB, float32 /255 exactly."""
    h, w = bgr.shape[:2]
    scale = min(1.0, TARGET_H / h, TARGET_W / w)
    nw, nh = (round(w * scale), round(h * scale)) if scale < 1.0 else (w, h)
    top, left = (TARGET_H - nh) // 2, (TARGET_W - nw) // 2
    dummy = np.zeros((h, w), dtype=np.uint8)
    padded, _ = letterbox(bgr, dummy, target_h=TARGET_H, target_w=TARGET_W)
    if padded.shape != (TARGET_H, TARGET_W, 3):
        raise RuntimeError('letterbox has unexpected dimensions')
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    return tensor.unsqueeze(0), (h, w, nh, nw, top, left)

def restore_mask_and_heat(prob: np.ndarray,
                          meta: tuple[int, int, int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Generate ORIGINAL-size visuals; decision stays at 640x256 frozen resolution."""
    h, w, nh, nw, top, left = meta
    crop = prob[top:top + nh, left:left + nw]
    small_binary = (crop >= FROZEN_THRESHOLD).astype(np.uint8)
    if crop.shape != (h, w):
        restored_mask = cv2.resize(small_binary, (w, h), interpolation=cv2.INTER_NEAREST)
        restored_prob = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        restored_mask, restored_prob = small_binary, crop
    return (restored_mask * 255).astype(np.uint8), restored_prob

def make_overlay(bgr: np.ndarray, mask_u8: np.ndarray) -> tuple[np.ndarray, int]:
    overlay = bgr.copy()
    defect = mask_u8 > 0
    if np.any(defect):
        tinted = overlay.astype(np.float32)
        tinted[defect] = tinted[defect] * 0.60 + np.array([0, 0, 255], np.float32) * 0.40
        overlay = tinted.clip(0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), thickness=2)
    return overlay, len(contours)
