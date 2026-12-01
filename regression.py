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


def contact_sheets(paths, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(paths), 18):
        canvas = Image.new('RGB', (1440, 850), '#d9d9d9')
        draw = ImageDraw.Draw(canvas)
        for i, path in enumerate(paths[offset:offset + 18]):
            x, y = i % 6 * 240, i // 6 * 280
            with Image.open(path) as original:
                image = original.convert('RGBA')
            image.thumbnail((232, 249))
            canvas.paste(image, (x + (240 - image.width) // 2, y + 3), image)
            draw.text((x + 4, y + 252), f'{offset + i + 1:02}. {path.stem[:34]}', fill='black')
        canvas.save(destination / f'contact-{offset // 18 + 1:02}.jpg', quality=89)


def measure(output, expected):
    with Image.open(output) as image:
        a = np.asarray(image.convert('RGBA'))
    h, w = a.shape[:2]
    mask = a[..., 3] > 0
    labels, count = ndi.label(mask, STRUCTURE)
    sizes = np.bincount(labels.ravel())
    minimum_gap = None
    nonwhite_rim = {border: 0 for border in (4, 5)}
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
            rim = envelope & ~ndi.binary_erosion(envelope, STRUCTURE, iterations=border)
            nonwhite_rim[border] += int((rim & ~np.all(a[expanded] == 255, axis=2)).sum())
    return dict(count=count, substantial=int(np.count_nonzero(sizes[1:] >= 300)),
                area=int(mask.sum()), exact_count=count == expected, gap=minimum_gap,
                width=w, height=h, canvas_ok=w * 4 == h * 7,
                transparent=bool((a[..., 3] == 0).any()), nonwhite_rim=nonwhite_rim)


def run_one(path, expected, run_dir, timeout, cli):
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
    row = dict(name=path.name, expected=expected, input_sha256=before)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        row.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        if output.is_file() and result.returncode == 0:
            row.update(measure(output, expected))
    except subprocess.TimeoutExpired:
        row['error'] = f'timed out after {timeout}s'
    except (ValueError, OSError) as exc:
        row['error'] = str(exc)
    row['seconds'] = round(time.monotonic() - started, 2)
    row['input_preserved'] = sha256(copied) == before
    row['geometry_pass'] = (
        row.get('returncode') == 0 and row['input_preserved'] and row.get('exact_count')
        and row.get('canvas_ok') and row.get('transparent')
        and (row.get('gap') is None or row['gap'] >= 3)
        and row['nonwhite_rim'][4] == 0
    )
    if expected == 0:
        row['geometry_pass'] = (
            row['input_preserved'] and row.get('returncode') == 1 and not output.exists()
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'regression-inputs')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'regression-manifest.json')
    parser.add_argument('--cli', type=Path, default=ROOT / 'sheet_cleanup.py')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=110)
    parser.add_argument('--contacts', action='store_true')
    args = parser.parse_args()
    paths = sorted(args.inputs.glob('*.png'), key=lambda p: p.name.casefold())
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
    checkpoint = args.run / 'results.jsonl'
    finished = {json.loads(line)['name'] for line in checkpoint.read_text().splitlines()} if checkpoint.exists() else set()
    todo = [path for path in paths if path.name not in finished][:args.batch]
    with checkpoint.open('a') as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, path, manifest.get(path.name), args.run, args.timeout, args.cli.resolve()) for path in todo]
        for future in as_completed(futures):
            row = future.result()
            log.write(json.dumps(row) + '\n')
            log.flush()
            os.fsync(log.fileno())
            print(f"{row['name']}: {row.get('count', 'no output')} / {row['expected']}, "
                  f"gap={row.get('gap', '?')}, {row['seconds']}s", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
