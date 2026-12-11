"""Single-image frozen inference and generation of artifacts."""
from __future__ import annotations
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from .config import FROZEN_THRESHOLD, TARGET_H, TARGET_W, COLUMNS
from .vision import read_bgr, write_png, preprocess, restore_mask_and_heat, make_overlay

def unique_output_relative(image_path: Path, root: Path) -> Path:
    rel = image_path.relative_to(root)
    # Append .png to full original filename to avoid clashes (a.jpg vs a.png).
    return rel.parent / (rel.name + '.png')

def run_one(path: Path, root: Path, output: Path, model: torch.nn.Module,
            device: torch.device, save_heatmap: bool) -> dict:
    t0 = time.perf_counter()
    result = {c: '' for c in COLUMNS}
    result['source'] = str(path)
    try:
        bgr = read_bgr(path)
        x, meta = preprocess(bgr)
        x = x.to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(x)
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - start) * 1000.0
        if prob.shape != (TARGET_H, TARGET_W) or not np.isfinite(prob).all():
            raise RuntimeError('model produced invalid probability map')
        # IMPORTANT: use model-grid decision, NOT restored mask, to match frozen test.
        pred_grid = (prob >= FROZEN_THRESHOLD)
        predicted_pixels = int(pred_grid.sum())
        h, w, nh, nw, top, left = meta
        content_pixels = int(pred_grid[top:top + nh, left:left + nw].sum())
        padding_only = bool(predicted_pixels > 0 and content_pixels == 0)
        decision = 'NG' if predicted_pixels > 0 else 'OK'
        mask, restored_prob = restore_mask_and_heat(prob, meta)
        overlay, n_contours = make_overlay(bgr, mask)
        rel = unique_output_relative(path, root)
        mask_path = output / 'masks' / rel
        overlay_path = output / 'overlays' / rel
        write_png(mask_path, mask)
        write_png(overlay_path, overlay)
        if save_heatmap:
            heat_u8 = np.clip(restored_prob * 255.0, 0, 255).astype(np.uint8)
            heatmap_path = output / 'heatmaps' / rel
            write_png(heatmap_path, cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS))
            result['heatmap_path'] = str(heatmap_path)
        result.update({
            'status': 'OK', 'decision': decision,
            'max_probability': f'{float(prob.max()):.10g}',
            'predicted_pixels_640x256': predicted_pixels,
            'predicted_pixels_in_content_640x256': content_pixels,
            'padding_only_detection': int(padding_only),
            'predicted_pixels_original': int(np.count_nonzero(mask)),
            'num_contours': n_contours,
            'original_width': bgr.shape[1], 'original_height': bgr.shape[0],
            'inference_ms': f'{infer_ms:.3f}',
            'mask_path': str(mask_path), 'overlay_path': str(overlay_path),
        })
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = f'{type(exc).__name__}: {exc}'
    result['end_to_end_ms'] = f'{(time.perf_counter() - t0) * 1000.0:.3f}'
    return result
