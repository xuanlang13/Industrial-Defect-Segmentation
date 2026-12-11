"""R18-RGB frozen inference: repeatability, isolation, and artifact reliability acceptance.

Run from the existing Windows project directory (activated conda environment):
    python test_industrial_inference_reliability.py --input KolektorSDD2\\train --samples 40

The test uses ONLY source photos from --input; it does NOT read GT, official TEST,
modify checkpoints, adjust thresholds, or measure model accuracy.  Runs the REAL
industrial_defect_infer_v2.py CLI three times (two batches + one single image),
plus fast negative-input checks.  Generated test images and outputs are kept in
an automatically versioned folder for auditability.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from detector import cli as infer
from detector.config import EXPECTED_SHA256, FROZEN_THRESHOLD
from detector.model import sha256_file
from detector.vision import read_bgr, write_png


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def spaced_sample(files: list[Path], count: int) -> list[Path]:
    if count <= 0:
        raise ValueError('--samples must be positive')
    if len(files) <= count:
        return files
    n = len(files)
    # Choose midpoint of evenly spaced bins, without replacement.
    return [files[min(n - 1, (2 * i + 1) * n // (2 * count))]
            for i in range(count)]


def run_cli(script: Path, cwd: Path, *args: object) -> dict:
    cmd = [sys.executable, str(script), *(str(x) for x in args)]
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True,
                       text=True, encoding='utf-8', errors='replace', check=False)
    return {'returncode': p.returncode,
            'stdout_tail': '\n'.join(p.stdout.splitlines()[-7:]),
            'stderr_tail': '\n'.join(p.stderr.splitlines()[-7:])}


def load_csv(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def png_bytes(path: Path) -> bytes:
    return np.fromfile(str(path), dtype=np.uint8).tobytes()


def build_inputs(originals: list[Path], folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    good: list[Path] = []
    for i, src in enumerate(originals):
        dst = folder / f'case_{i:03d}_{src.stem}{src.suffix.lower()}'
        shutil.copyfile(src, dst)
        good.append(dst)

    # Unicode and spaces in input filenames and paths, without touching source files.
    unicode_image = folder / '中文 空格-缺陷图像.png'
    img0 = read_bgr(originals[0])
    write_png(unicode_image, img0)
    good.append(unicode_image)

    # Different image formats sharing one stem should have distinct artifact names.
    bmp = folder / f'{good[0].stem}.bmp'
    ok, encoded = cv2.imencode('.bmp', img0)
    if not ok:
        raise RuntimeError('failed to encode BMP test fixture')
    encoded.tofile(str(bmp))
    good.append(bmp)

    nested_dir = folder / '子目录 与空格'
    nested_dir.mkdir()
    nested = nested_dir / 'nested_image.png'
    write_png(nested, img0)
    good.append(nested)

    # Explicit GT and named copies must be excluded, not inferred from image content.
    excluded = [folder / f'{good[0].stem}_GT.png',
                folder / f'{good[0].stem}_GT (copy).png',
                folder / f'{good[0].stem} (copy).png']
    for p in excluded:
        shutil.copyfile(good[0], p)

    # Corrupted/empty images must generate isolated per-image ERROR rows.
    corrupted = [folder / 'bad_empty.png', folder / 'bad_corrupted.png']
    corrupted[0].write_bytes(b'')
    corrupted[1].write_bytes(b'not a real PNG image\x00\x01')

    return {'good': good, 'excluded': excluded, 'bad': corrupted,
            'single': good[0], 'unicode': unicode_image, 'bmp': bmp,
            'nested': nested}


def record(checks: list[dict], name: str, ok: bool, detail: str) -> None:
    checks.append({'check': name, 'status': 'PASS' if ok else 'FAIL', 'detail': detail})
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {detail}', flush=True)


def file_report_path(row: dict, kind: str) -> Path:
    return Path(row[kind])


def rows_by_source(rows: list[dict]) -> dict[str, dict]:
    return {str(Path(r['source']).resolve()).casefold(): r for r in rows}


def check_batch(checks: list[dict], label: str, out: Path,
                execution: dict, fixture: dict, checkpoint_expected: str) -> tuple[dict[str, dict], str]:
    csv_path = out / 'predictions.csv'
    info_path = out / 'run_info.json'
    if not (csv_path.is_file() and info_path.is_file()):
        record(checks, label + ' CLI output', False,
               'missing CSV or run_info.json; return=' + str(execution['returncode'])
               + '; stderr=' + execution['stderr_tail'][-350:])
        return {}, ''
    rows = load_csv(csv_path)
    info = json.loads(info_path.read_text(encoding='utf-8'))
    by_source = rows_by_source(rows)
    good_keys = {str(x.resolve()).casefold() for x in fixture['good']}
    bad_keys = {str(x.resolve()).casefold() for x in fixture['bad']}
    expected_keys = good_keys | bad_keys
    actual_keys = set(by_source)
    expected_statuses = all(by_source[k]['status'] == 'OK' for k in good_keys if k in by_source) \
        and all(by_source[k]['status'] == 'ERROR' for k in bad_keys if k in by_source)
    record(checks, label + ' isolated failures',
           actual_keys == expected_keys and expected_statuses and execution['returncode'] == 2,
           f'expected {len(good_keys)} successful, {len(bad_keys)} failures; got '
           f'{len(rows)} rows; exit={execution["returncode"]}')
    record(checks, label + ' completed-with-errors state',
           info.get('run_status') == 'completed_with_errors'
           and info.get('successful_images') == len(good_keys)
           and info.get('failed_images') == len(bad_keys),
           'run_status=' + str(info.get('run_status')))
    record(checks, label + ' artifact deep-audit',
           info.get('artifact_audit_mode') == 'deep'
           and info.get('artifact_audit_issues') == [],
           f'issues={len(info.get("artifact_audit_issues", []))}')
    skipped_path = out / 'skipped_files.csv'
    skipped = load_csv(skipped_path) if skipped_path.is_file() else []
    reasons = sorted(x['reason'] for x in skipped)
    record(checks, label + ' skip GT/copies',
           len(skipped) == 3 and reasons == sorted(['ground_truth_annotation'] * 2 + ['named_copy']),
           f'excluded={len(skipped)}, reasons={reasons}')
    record(checks, label + ' frozen checkpoint/threshold',
           info.get('checkpoint_sha256') == checkpoint_expected
           and info.get('threshold') == FROZEN_THRESHOLD,
           'checkpoint SHA and t=0.20 match frozen protocol')
    record(checks, label + ' no duplicate sources',
           len(by_source) == len(rows), f'rows={len(rows)}, unique_sources={len(by_source)}')

    # Even two images with same stem in PNG/BMP must have unique output paths.
    success = [r for r in rows if r['status'] == 'OK']
    masks = [str(Path(r['mask_path']).resolve()).casefold() for r in success]
    overlays = [str(Path(r['overlay_path']).resolve()).casefold() for r in success]
    record(checks, label + ' unique artifact paths',
           len(masks) == len(set(masks)) and len(overlays) == len(set(overlays))
           and all(Path(r['mask_path']).is_file() and Path(r['overlay_path']).is_file()
                   for r in success), f'valid_outputs={len(success)}')
    return by_source, sha256(csv_path)


def main() -> int:
    ap = argparse.ArgumentParser(description='Run frozen inference reliability acceptance with real CLI')
    ap.add_argument('--input', type=Path, required=True,
                    help='Folder with valid source images (e.g. KolektorSDD2\\train)')
    ap.add_argument('--samples', type=int, default=40,
                    help='Number of real source images, before adding synthetic edge cases (default 40)')
    ap.add_argument('--output', type=Path, default=Path('outputs/engineering_reliability'))
    ap.add_argument('--checkpoint', type=Path, default=infer.DEFAULT_CHECKPOINT)
    ap.add_argument('--cpu', action='store_true', help='Force CPU inference for debugging')
    args = ap.parse_args()

    project = Path(__file__).resolve().parent.parent
    cli = project / 'run_detector.py'
    if not cli.is_file():
        ap.error('industrial_defect_infer_v2.py must be alongside this script')
    if not args.input.is_dir():
        ap.error('--input must be a folder containing original photographs')
    if args.samples <= 0:
        ap.error('--samples must be positive')
    originals, _, ignored = infer.enumerate_images(args.input, recursive=False)
    selected = spaced_sample(originals, args.samples)
    if not selected:
        ap.error('no usable source images')

    # Validate the model once to give a clear error before creating fixtures.
    ckpt_path = args.checkpoint if args.checkpoint.is_absolute() else project / args.checkpoint
    if not ckpt_path.is_file():
        ap.error('checkpoint missing: ' + str(ckpt_path))
    checkpoint_hash = sha256_file(ckpt_path)
    if checkpoint_hash != EXPECTED_SHA256:
        ap.error('checkpoint does not match frozen independent test SHA256')
    if args.output.resolve().is_relative_to(args.input.resolve()):
        ap.error('--output cannot be within the image source folder')

    root, redirected = infer.reserve_output_dir(args.output)
    root = root.resolve()
    fixture = build_inputs(selected, root / 'fixture_inputs')
    expected_good = len(fixture['good'])
    checks: list[dict] = []
    commands: dict[str, dict] = {}
    flags = ['--cpu'] if args.cpu else []
    print(f'Frozen reliability check: {len(selected)} selected + 3 valid edge-case files, '
          f'2 corrupt files, 3 excluded files; checkpoint={checkpoint_hash[:12]}...')
    print(f'Reports: {root}; versioned_output={redirected}')

    main_out = root / 'batch'
    args_batch = ('--input', fixture['good'][0].parent,
                  '--output', main_out, '--checkpoint', ckpt_path,
                  '--recursive', '--deep-audit', *flags)
    commands['batch_1'] = run_cli(cli, project, *args_batch)
    a, csv_before = check_batch(checks, 'Batch1', main_out,
                                commands['batch_1'], fixture, checkpoint_hash)

    # Rerun with the SAME desired output path. CLI must allocate batch_run001.
    commands['batch_2'] = run_cli(cli, project, *args_batch)
    second_out = main_out.with_name(main_out.name + '_run001')
    b, _ = check_batch(checks, 'Batch2', second_out,
                       commands['batch_2'], fixture, checkpoint_hash)
    record(checks, 'Repeated run does not overwrite batch1',
           second_out.is_dir() and (main_out / 'predictions.csv').is_file()
           and sha256(main_out / 'predictions.csv') == csv_before,
           f'first={main_out.name}, second={second_out.name}')

    if a and b:
        a_valid = {k: v for k, v in a.items() if v['status'] == 'OK'}
        b_valid = {k: v for k, v in b.items() if v['status'] == 'OK'}
        same_decisions = a_valid.keys() == b_valid.keys() and all(
            a_valid[k]['decision'] == b_valid[k]['decision'] and
            a_valid[k]['predicted_pixels_640x256'] == b_valid[k]['predicted_pixels_640x256'] and
            a_valid[k]['predicted_pixels_original'] == b_valid[k]['predicted_pixels_original']
            for k in a_valid)
        record(checks, 'Repeated inference OK/NG and pixel counts identical',
               same_decisions, f'compared={len(a_valid)} valid source images')
        binary_identical = a_valid.keys() == b_valid.keys() and all(
            sha256(file_report_path(a_valid[k], 'mask_path')) == sha256(file_report_path(b_valid[k], 'mask_path'))
            for k in a_valid)
        record(checks, 'Repeated inference mask files byte-identical',
               binary_identical, f'compared={len(a_valid)} masks')
        vis_identical = a_valid.keys() == b_valid.keys() and all(
            sha256(file_report_path(a_valid[k], 'overlay_path')) == sha256(file_report_path(b_valid[k], 'overlay_path'))
            for k in a_valid)
        record(checks, 'Repeated inference overlays byte-identical',
               vis_identical, f'compared={len(a_valid)} overlays')

    # Actual single-image CLI path; compare its predictions to batch, not just core functions.
    single_out = root / 'single'
    commands['single'] = run_cli(cli, project, '--input', fixture['single'],
                                 '--output', single_out, '--checkpoint', ckpt_path,
                                 '--deep-audit', *flags)
    single_csv = single_out / 'predictions.csv'
    single_rows = load_csv(single_csv) if single_csv.exists() else []
    key_single = str(fixture['single'].resolve()).casefold()
    in_batch = a.get(key_single)
    in_single = single_rows[0] if len(single_rows) == 1 else None
    single_agrees = bool(in_batch and in_single and commands['single']['returncode'] == 0 and
                         in_single['status'] == 'OK' and
                         in_batch['decision'] == in_single['decision'] and
                         in_batch['predicted_pixels_640x256'] == in_single['predicted_pixels_640x256'] and
                         in_batch['predicted_pixels_original'] == in_single['predicted_pixels_original'] and
                         sha256(Path(in_batch['mask_path'])) == sha256(Path(in_single['mask_path'])) and
                         sha256(Path(in_batch['overlay_path'])) == sha256(Path(in_single['overlay_path'])))
    record(checks, 'Single-image CLI equals batch CLI', single_agrees,
           f'result_rows={len(single_rows)}, exit={commands["single"]["returncode"]}')

    # Explicit bad inputs must fail before trying to load the GPU model or creating a success report.
    empty_input = root / 'empty_folder'
    empty_input.mkdir()
    commands['empty'] = run_cli(cli, project, '--input', empty_input,
                                '--output', root / 'empty_output', *flags)
    record(checks, 'Empty folder rejected',
           commands['empty']['returncode'] != 0 and not (root / 'empty_output' / 'predictions.csv').exists(),
           f'exit={commands["empty"]["returncode"]}')
    unsupported = root / 'unsupported.txt'
    unsupported.write_text('This is not an image', encoding='utf-8')
    commands['unsupported'] = run_cli(cli, project, '--input', unsupported,
                                      '--output', root / 'unsupported_output', *flags)
    record(checks, 'Unsupported extension rejected',
           commands['unsupported']['returncode'] != 0 and not (root / 'unsupported_output' / 'predictions.csv').exists(),
           f'exit={commands["unsupported"]["returncode"]}')

    passed = sum(x['status'] == 'PASS' for x in checks)
    report = {
        'purpose': 'frozen single/batch reliability acceptance (not accuracy evaluation)',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'result': 'PASS' if passed == len(checks) else 'FAIL',
        'passed': passed, 'total': len(checks),
        'checkpoint_sha256': checkpoint_hash,
        'threshold': FROZEN_THRESHOLD,
        'device_requested': 'cpu' if args.cpu else 'cuda-if-available',
        'real_selected_samples': len(selected),
        'test_fixture_valid_images': expected_good,
        'test_fixture_corrupt_images': 2,
        'test_fixture_excluded_images': 3,
        'source_folder': str(args.input),
        'result_directory': str(root),
        'checks': checks,
        'command_runs': commands,
        'notes': [
            'PASS is a functional engineering reliability result, NOT recognition accuracy or long-duration reliability.',
            'The generated fixture uses copies of non-GT images from the requested --input and synthetic malformed files.',
            'The batch CLI is expected to return exit code 2 because exactly two images are intentionally damaged.',
            'Tests do not read or evaluate the official TEST split and do not alter the model/threshold.',
            'Identical outputs across two sequential runs do not prove repeatability across hardware/drivers/environments.',
        ],
    }
    (root / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [
        'FROZEN INDUSTRIAL DEFECT INFERENCE — RELIABILITY ACCEPTANCE',
        f'Result: {report["result"]} ({passed}/{len(checks)} checks passed)',
        f'Images: {expected_good} valid, 2 intentionally corrupt, 3 intentionally excluded',
        f'Model SHA256: {checkpoint_hash}',
        f'Frozen threshold: {FROZEN_THRESHOLD}',
        'Note: batch CLI exit code 2 is EXPECTED because corrupt images are injected.',
        '',
    ]
    lines += [f'{c["status"]}: {c["check"]} — {c["detail"]}' for c in checks]
    lines += ['', 'Acceptance is about program behavior, not model accuracy.',
              'Official TEST is not read; no model or threshold modification.', '']
    (root / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    with (root / 'checks.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['check', 'status', 'detail'])
        writer.writeheader()
        writer.writerows(checks)
    print(f'\n{report["result"]}: {passed}/{len(checks)} checks; report: {root / "report.txt"}')
    return 0 if report['result'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
