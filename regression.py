#!/usr/bin/env python3
"""Run bounded, resumable regressions from an explicit expected-count manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

STRUCTURE = np.ones((3, 3), dtype=bool)
ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def contact_sheets(paths, destination, compare=False):
    destination.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(paths), 18):
        cell_height = 340 if compare else 280
        canvas = Image.new('RGB', (1440, cell_height * 3), '#6f6f6f')
        draw = ImageDraw.Draw(canvas)
        for i, path in enumerate(paths[offset:offset + 18]):
            x, y = i % 6 * 240, i // 6 * cell_height
            inputs = [path.parent / 'input.png', path] if compare else [path]
            for row, input_path in enumerate(inputs):
                with Image.open(input_path) as original:
                    image = original.convert('RGBA')
                image.thumbnail((232, 146 if compare else 249))
                canvas.paste(image, (x + (240 - image.width) // 2, y + 3 + row * 150), image)
            name = path.parent.name if compare else path.stem
            draw.text((x + 4, y + cell_height - 24), f'{offset + i + 1:02}. {name[:34]}', fill='white')
        canvas.save(destination / f'contact-{offset // 18 + 1:02}.jpg', quality=89)


def measure(output, expected):
    with Image.open(output) as image:
        a = np.asarray(image.convert('RGBA'))
    h, w = a.shape[:2]
    mask = a[..., 3] > 0
    labels, count = ndi.label(mask, STRUCTURE)
    sizes = np.bincount(labels.ravel())
    minimum_gap = None
    nonwhite_rim = {border: 0 for border in (3, 4, 5)}
    unbounded = 6
    for label, region in enumerate(ndi.find_objects(labels), 1):
        expanded = tuple(slice(max(0, s.start - unbounded), min(n, s.stop + unbounded))
                         for s, n in zip(region, mask.shape))
        piece = labels[expanded] == label
        other = mask[expanded] & ~piece
        gap = next((g for g in range(6)
                    if (ndi.binary_dilation(piece, STRUCTURE, iterations=g + 1) & other).any()), 6)
        minimum_gap = gap if minimum_gap is None else min(minimum_gap, gap)
        for border in nonwhite_rim:
            envelope = ndi.binary_fill_holes(piece)
            rim = piece & ~ndi.binary_erosion(envelope, STRUCTURE, iterations=border)
            nonwhite_rim[border] += int((rim & ~np.all(a[expanded][..., :3] == 255, axis=2)).sum())
    return dict(count=count, substantial=int(np.count_nonzero(sizes[1:] >= 300)),
                area=int(mask.sum()), exact_count=count == expected, gap=minimum_gap,
                width=w, height=h, canvas_ok=w * 4 == h * 7,
                transparent=bool((a[..., 3] == 0).any()), nonwhite_rim=nonwhite_rim)


def run_one(path, expected, run_dir, timeout, cli, anchors=None, expected_rims=None):
    folder = run_dir / path.stem
    folder.mkdir(exist_ok=True)
    copied = folder / 'input.png'
    output = folder / 'input-clean.png'
    for stale in (output, folder / 'input-report.json'):
        stale.unlink(missing_ok=True)
    shutil.copy2(path, copied)
    before = sha256(path)
    started = time.monotonic()
    cmd = [sys.executable, '-B', str(cli), '--copy', '--debug', str(copied)]
    if anchors:
        cmd.extend(('--anchors', json.dumps(anchors)))
    row = dict(name=path.name, expected=expected, input_sha256=before, guided=anchors is not None)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        row.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        if output.is_file() and result.returncode == 0:
            row.update(measure(output, expected))
            report = folder / 'input-report.json'
            if report.is_file():
                stages = json.loads(report.read_text()).get('stages', [])
                details = next((stage['details'] for stage in stages if stage['stage'] in ('add-rims', 'normalize')), {})
                keys = ('background', 'segmentation', 'bridged_fragments', 'bridge_pixels',
                        'source_deep_pixels_omitted', 'source_deep_pale_pixels_omitted',
                        'retained_artwork_rgba_preserved', 'replaced_white_borders', 'border_actions',
                        'separation_pixels', 'review_note', 'guided_trim_pixels',
                        'verified_artwork_pixels', 'changed_artwork_pixels', 'unowned_exterior_pixels',
                        'nonwhite_added_rim_pixels', 'measured_minimum_gap_px',
                        'rim_width_p10_p90_by_artwork', 'background_omitted_dark_pixels')
                row['details'] = {key: details[key] for key in keys if key in details}
    except subprocess.TimeoutExpired:
        row['error'] = f'timed out after {timeout}s'
    except (ValueError, OSError) as exc:
        row['error'] = str(exc)
    row['seconds'] = round(time.monotonic() - started, 2)
    row['input_preserved'] = sha256(copied) == before
    border_actions = row.get('details', {}).get('border_actions', [])
    # Retained thin rims can be three pixels through portions of the contour.
    # Fully redrawn sheets should still have a four-pixel outer white shell.
    shell_depth = 3 if any(entry['action'] in ('keep', 'polish') for entry in border_actions) else 4
    row['geometry_pass'] = (
        row.get('returncode') == 0 and row['input_preserved'] and row.get('exact_count')
        and row.get('canvas_ok') and row.get('transparent')
        and (row.get('gap') is None or row['gap'] >= 3)
        and row['nonwhite_rim'][shell_depth] == 0
        and not any(row.get('details', {}).get(key, 0)
                    for key in ('changed_artwork_pixels', 'unowned_exterior_pixels', 'nonwhite_added_rim_pixels'))
    )
    if expected == 0:
        row['geometry_pass'] = (
            row['input_preserved'] and row.get('returncode') == 1 and not output.exists()
        )
    if expected_rims is not None:
        row['expected_replaced_white_borders'] = expected_rims
        replacements = row.get('details', {}).get('replaced_white_borders', [])
        row['rim_replacement_pass'] = (
            len(replacements) == expected_rims and row['geometry_pass']
        )
        if row['rim_replacement_pass']:
            repeated = folder / 'repeat.png'
            repeated_output = folder / 'repeat-clean.png'
            repeated_output.unlink(missing_ok=True)
            shutil.copy2(output, repeated)
            try:
                repeat = subprocess.run([sys.executable, '-B', str(cli), '--copy', str(repeated)],
                                        capture_output=True, text=True, timeout=timeout)
                if repeat.returncode == 0:
                    with Image.open(output) as first, Image.open(repeated_output) as second:
                        row['repeat_pixel_match'] = bool(np.array_equal(np.asarray(first), np.asarray(second)))
                else:
                    row['repeat_error'] = repeat.stderr
            except subprocess.TimeoutExpired:
                row['repeat_error'] = f'timed out after {timeout}s'
            row['rim_replacement_pass'] &= row.get('repeat_pixel_match', False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'regression-inputs')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'regression-manifest.json')
    parser.add_argument('--expected-rims', type=Path, default=ROOT / 'regression-expected-rims.json',
                        help='Expected numbers of replaced borders for annotated cases')
    parser.add_argument('--cli', type=Path, default=ROOT / 'sheet_cleanup.py')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=110)
    parser.add_argument('--contacts', action='store_true', help='Create contact sheets of original inputs')
    parser.add_argument('--compare', action='store_true', help='Create before/after sheets from a completed run')
    parser.add_argument('--guides', type=Path, help='JSON mapping of optional operator-marked sticker centers')
    parser.add_argument('--check', action='store_true', help='Exit unsuccessfully for incomplete runs or failed cases')
    parser.add_argument('--guided-only', action='store_true', help='Run only the cases with marked centers')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.batch < 1 or args.timeout < 1:
        parser.error('Specify 1–8 workers and a positive batch size and timeout')
    if args.compare:
        paths = sorted(args.run.glob('*/input-clean.png'), key=lambda p: p.parent.name.casefold())
        if not paths:
            parser.error(f'No cleanup outputs in {args.run}')
        contact_sheets(paths, args.run / 'review', compare=True)
        return 0
    paths = sorted((path for path in args.inputs.glob('*.png') if not path.stem.casefold().endswith('xx')),
                   key=lambda path: path.name.casefold())
    if not paths:
        parser.error(f'No PNG inputs in {args.inputs}')
    args.run.mkdir(parents=True, exist_ok=True)
    if args.contacts:
        contact_sheets(paths, args.run)
        return 0
    manifest = json.loads(args.manifest.read_text())
    missing = [path.name for path in paths if path.name not in manifest]
    if missing:
        parser.error(f'Missing expected counts for: {missing}')
    expected_rims = json.loads(args.expected_rims.read_text()) if args.expected_rims.exists() else {}
    if any(not isinstance(count, int) or not 0 <= count <= manifest.get(case, -1)
           for case, count in expected_rims.items()):
        parser.error('Expected border counts must be between zero and the expected sticker count')
    guides = json.loads(args.guides.read_text()) if args.guides else {}
    if any(len(points) != manifest.get(case) for case, points in guides.items()):
        parser.error('Each guided case must have one mark per expected sticker')
    if args.guided_only:
        if not guides:
            parser.error('--guided-only requires a nonempty --guides file')
        paths = [path for path in paths if path.name in guides]
    signature = args.run / 'run.json'
    sources = sorted(args.cli.resolve().parent.glob('*.py'))
    current = {'cli_sha256': {source.name: sha256(source) for source in sources},
               'manifest_sha256': sha256(args.manifest),
               'expected_rims': expected_rims,
               'guides_sha256': sha256(args.guides) if args.guides else None,
               'guided_only': args.guided_only, 'inputs': str(args.inputs.resolve())}
    if signature.exists() and json.loads(signature.read_text()) != current:
        parser.error('Run settings or code changed. Use a fresh --run directory.')
    if not signature.exists():
        signature.write_text(json.dumps(current, indent=2, sort_keys=True) + '\n')
    checkpoint = args.run / 'results.jsonl'
    finished = {json.loads(line)['name'] for line in checkpoint.read_text().splitlines()} if checkpoint.exists() else set()
    remaining = [path for path in paths if path.name not in finished]
    if args.check:
        if not checkpoint.exists():
            parser.error('No results to check')
        records = [json.loads(line) for line in checkpoint.read_text().splitlines()]
        failures = [row for row in records
                    if not row.get('geometry_pass') or not row.get('rim_replacement_pass', True)]
        print(f'{len(records) - len(failures)}/{len(paths)} passed, {len(remaining)} pending, '
              f'{len(failures)} failed')
        return int(bool(remaining or failures))
    todo = remaining[:args.batch]
    with checkpoint.open('a') as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, path, manifest[path.name], args.run, args.timeout,
                        args.cli.resolve(), guides.get(path.name), expected_rims.get(path.name)): path
            for path in todo
        }
        for future in as_completed(futures):
            try:
                row = future.result()
            except (OSError, ValueError) as exc:
                path = futures[future]
                row = dict(name=path.name, expected=manifest[path.name], error=str(exc), seconds=0,
                           geometry_pass=False)
            log.write(json.dumps(row) + '\n')
            log.flush()
            os.fsync(log.fileno())
            print(f"{row['name']}: {row.get('count', 'no output')} / {row['expected']}, "
                  f"gap={row.get('gap', '?')}, {row['seconds']}s", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
