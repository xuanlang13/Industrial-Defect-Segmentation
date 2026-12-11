"""CLI for independent deployment of frozen industrial defect inference."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
import torch
from .config import FROZEN_THRESHOLD, EXPECTED_SHA256, DEFAULT_CHECKPOINT, TARGET_H, TARGET_W, SUFFIXES, COPY_SUFFIX, COLUMNS
from .model import load_frozen_model
from .engine import run_one

def classify_excluded_source(path: Path, include_copies: bool = False) -> str | None:
    """Identify explicit annotation and Windows-style copy names, not all similar images.

    Does not use labels or ground-truth contents.  Avoids accidentally treating
    '10301_GT (copy).png' as a photograph.
    """
    stem = path.stem.strip()
    copy_match = COPY_SUFFIX.search(stem)
    normalized_stem = stem[:copy_match.start()].rstrip() if copy_match else stem
    if normalized_stem.casefold().endswith('_gt'):
        return 'ground_truth_annotation'
    if copy_match and not include_copies:
        return 'named_copy'
    return None

def enumerate_images(inp: Path, recursive: bool,
                     include_copies: bool = False) -> tuple[list[Path], Path, list[dict]]:
    """Scan sources once and retain an auditable record of skipped image files."""
    if inp.is_file():
        if inp.suffix.lower() not in SUFFIXES:
            raise ValueError('input is not a supported image: ' + str(inp))
        why = classify_excluded_source(inp, include_copies)
        if why:
            raise ValueError(f'input excluded ({why}): {inp}; '
                             'use --include-copies for ordinary image copies')
        return [inp], inp.parent, []
    if not inp.is_dir():
        raise FileNotFoundError('input file or directory not found: ' + str(inp))
    iterator = inp.rglob('*') if recursive else inp.iterdir()
    candidates = sorted((p for p in iterator if p.is_file() and p.suffix.lower() in SUFFIXES),
                        key=lambda p: str(p).casefold())
    files, skipped = [], []
    for p in candidates:
        reason = classify_excluded_source(p, include_copies)
        if reason:
            skipped.append({'source': str(p), 'reason': reason})
        else:
            files.append(p)
    if not files:
        raise ValueError('no supported source images after filtering: ' + str(inp))
    return files, inp, skipped

def reserve_output_dir(wanted: Path) -> tuple[Path, bool]:
    """Never mix/overwrite runs. Use _run001, _run002... for occupied output dirs."""
    if wanted.exists() and not wanted.is_dir():
        raise ValueError('--output must point to a directory')
    if wanted.exists() and not any(wanted.iterdir()):
        return wanted, False
    if not wanted.exists():
        wanted.mkdir(parents=True, exist_ok=False)
        return wanted, False
    for i in range(1, 10000):
        candidate = wanted.with_name(f'{wanted.name}_run{i:03d}')
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate, True
        except FileExistsError:
            continue
    raise RuntimeError('Could not reserve an unused output folder')

def verify_saved_artifacts(rows: list[dict], heatmap: bool, deep: bool = False) -> list[str]:
    """Validate file existence, row invariants, and optionally decoded images."""
    issues, paths = [], set()
    for idx, row in enumerate(rows, 1):
        if row['status'] != 'OK':
            continue
        grid_n = int(row['predicted_pixels_640x256'])
        if row['decision'] != ('NG' if grid_n > 0 else 'OK'):
            issues.append(f'row {idx}: decision and predicted pixel count disagree')
        expected_padding = int(grid_n > 0 and int(row['predicted_pixels_in_content_640x256']) == 0)
        if int(row['padding_only_detection']) != expected_padding:
            issues.append(f'row {idx}: padding-only indicator inconsistent')
        for field in ('mask_path', 'overlay_path') + (('heatmap_path',) if heatmap else ()):
            target = Path(row[field]) if row[field] else None
            if target is None or not target.is_file() or target.stat().st_size == 0:
                issues.append(f'row {idx}: missing/empty {field}: {row[field]}')
            elif str(target.resolve()).casefold() in paths:
                issues.append(f'row {idx}: duplicate artifact path: {target}')
            else:
                paths.add(str(target.resolve()).casefold())
                if deep:
                    try:
                        encoded = np.fromfile(str(target), dtype=np.uint8)
                        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
                        if image is None:
                            issues.append(f'row {idx}: cannot decode {field}: {target}')
                            continue
                        expected_shape = (int(row['original_height']), int(row['original_width']))
                        if image.shape[:2] != expected_shape:
                            issues.append(f'row {idx}: dimensions mismatch in {field}: '
                                          f'{image.shape[:2]} vs {expected_shape}')
                        if field == 'mask_path':
                            if image.ndim != 2 or not np.isin(image, [0, 255]).all():
                                issues.append(f'row {idx}: mask is not 8-bit binary: {target}')
                            elif np.count_nonzero(image) != int(row['predicted_pixels_original']):
                                issues.append(f'row {idx}: mask predicted-pixel count mismatch')
                    except Exception as exc:
                        issues.append(f'row {idx}: cannot verify {field}: {exc}')
    return issues

def main() -> None:
    ap = argparse.ArgumentParser(description='Frozen R18-RGB defect inference, versioned output and artifact audit')
    ap.add_argument('--input', type=Path, required=True, help='Image file or directory')
    ap.add_argument('--output', type=Path, default=Path('outputs/industrial_inference'))
    ap.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument('--recursive', action='store_true', help='Search subdirectories')
    ap.add_argument('--heatmap', action='store_true', help='Also export probability heatmaps')
    ap.add_argument('--cpu', action='store_true', help='Force CPU for compatibility/debugging')
    ap.add_argument('--deep-audit', action='store_true',
                    help='Decode all generated images, verify dimensions and binary mask pixel counts')
    ap.add_argument('--include-copies', action='store_true',
                    help='Include image filenames ending in (copy) or (副本); GT masks always excluded')
    args = ap.parse_args()

    # Validate input and output relation BEFORE creating any output.
    files, root, skipped = enumerate_images(args.input, args.recursive, args.include_copies)
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        ap.error('--output may not be in the input image directory')
    if args.output.exists() and not args.output.is_dir():
        ap.error('--output must be a directory')

    # Validate frozen checkpoint before output folder allocation.
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    model, ckpt, model_hash = load_frozen_model(args.checkpoint, device)
    output, redirected = reserve_output_dir(args.output)
    if redirected:
        print(f'Output directory already contained files; safely using: {output}', flush=True)
    print(f'Input images={len(files)}, excluded={len(skipped)}, device={device}', flush=True)

    run_meta = {
        'run_status': 'in_progress',
        'model': 'R18_RGB_seed456', 'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': model_hash, 'threshold': FROZEN_THRESHOLD,
        'operating_rule': 'NG if ANY model-grid pixel >= threshold',
        'input': str(args.input), 'image_count': len(files),
        'excluded_image_count': len(skipped),
        'excluded_annotation_count': sum(x['reason'] == 'ground_truth_annotation' for x in skipped),
        'excluded_named_copy_count': sum(x['reason'] == 'named_copy' for x in skipped),
        'include_copies': bool(args.include_copies),
        'input_tensor_shape': [1, 3, TARGET_H, TARGET_W],
        'network': 'ResNet18UNetRGB_controlled_v1',
        'checkpoint_epoch': ckpt.get('epoch'),
        'device': str(device),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'output_directory': str(output),
        'note': 'GT-free inference; no training, no calibration, no model selection',
    }
    info_path = output / 'run_info.json'
    info_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding='utf-8')
    if skipped:
        with (output / 'skipped_files.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=['source', 'reason'])
            writer.writeheader()
            writer.writerows(skipped)

    rows = []
    # Retain partial results if interrupted, never pretend the run completed.
    partial = output / 'predictions.partial.csv'
    with partial.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, p in enumerate(files, 1):
            row = run_one(p, root, output, model, device, args.heatmap)
            rows.append(row)
            writer.writerow(row)
            f.flush()
            suffix = row['decision'] if row['status'] == 'OK' else 'ERROR'
            print(f'[{i}/{len(files)}] {suffix}  {p.name}', flush=True)
            if row['error']:
                print('    ' + row['error'], file=sys.stderr, flush=True)

    issues = verify_saved_artifacts(rows, args.heatmap, deep=args.deep_audit)
    n_ok = sum(r['status'] == 'OK' for r in rows)
    n_ng = sum(r['status'] == 'OK' and r['decision'] == 'NG' for r in rows)
    n_failed = len(rows) - n_ok
    n_padding_only = sum(r.get('padding_only_detection') == 1 for r in rows)

    # A successful run has a final predictions.csv; partial CSV remains only
    # for interrupted runs. Nonzero errors are kept in CSV and reflected in status.
    report_path = output / 'predictions.csv'
    partial.replace(report_path)
    run_meta.update({
        'run_status': 'completed' if n_failed == 0 and not issues else 'completed_with_errors',
        'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'successful_images': n_ok, 'ng_images': n_ng, 'ok_images': n_ok - n_ng,
        'failed_images': n_failed, 'padding_only_detections': n_padding_only,
        'artifact_audit_mode': 'deep' if args.deep_audit else 'fast',
        'artifact_audit_issues': issues,
    })
    info_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Completed: {n_ok}/{len(rows)} successful; NG={n_ng}; OK={n_ok-n_ng}; errors={n_failed}')
    print('Results:', report_path)
    print('Artifact audit:', 'PASS' if not issues else f'FAIL ({len(issues)} issues)')
    print('Note: OK/NG means model prediction only, NOT ground-truth correctness.')
    if n_padding_only:
        print(f'Warning: {n_padding_only} NG decisions arose solely from letterbox padding. '
              'See padding_only_detection; protocol remains frozen.')
    if issues:
        for issue in issues[:10]:
            print('Audit issue:', issue, file=sys.stderr)
    if n_failed or issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
