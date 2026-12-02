"""Integration tests for the on-disk sticker-sheet CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from regression import measure

CLI = Path(__file__).with_name('sheet_cleanup.py')
IVORY = (252, 239, 216, 255)


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, *args, ok=True):
        result = subprocess.run([sys.executable, '-B', str(CLI), *map(str, args)],
                                capture_output=True, text=True, timeout=45)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def draw_sheet(self, path, pitch=None, joins=False):
        w, h = 616, 352
        if pitch:
            yy, xx = np.ogrid[:h, :w]
            board = np.where((xx // pitch + yy // pitch) % 2, 252, 173).astype(np.uint8)
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = board[..., None]
            rgba[:, :, 3] = 255
            image = Image.fromarray(rgba)
        else:
            image = Image.new('RGBA', (w, h))
        draw = ImageDraw.Draw(image)
        shapes = ((27, 33, 168, 142), (198, 33, 340, 142), (87, 201, 364, 309))
        for x, y, right, bottom in shapes:
            draw.rounded_rectangle((x, y, right, bottom), 18, fill='#354c8f')
            draw.rectangle((x + 25, y + 25, x + 78, y + 48), fill=IVORY)
            draw.rectangle((x + 25, y + 56, x + 78, y + 70), fill='white')
        if joins:
            draw.rectangle((145, 58, 220, 115), fill='#354c8f')
        image.save(path)

    def geometry(self, path, expected, border=5):
        qa = measure(path, expected)
        self.assertTrue(qa['exact_count'], qa)
        self.assertTrue(qa['canvas_ok'], qa)
        self.assertTrue(qa['transparent'], qa)
        self.assertGreaterEqual(qa['gap'], 3)
        self.assertEqual(qa['nonwhite_rim'][border], 0, qa)

    def test_checkerboard_sizes_and_ivory(self):
        for pitch in (1, 3, 17, 57, 117):
            with self.subTest(pitch=pitch):
                original = self.root / f'pitch-{pitch}.png'
                self.draw_sheet(original, pitch)
                source = original.read_bytes()
                self.cli('--copy', '--gap', 3, '--border', 4, original)
                output = original.with_name(f'{original.stem}-clean.png')
                self.assertEqual(original.read_bytes(), source)
                self.geometry(output, 3, border=4)
                data = np.asarray(Image.open(output).convert('RGBA'))
                self.assertEqual(np.count_nonzero(np.all(data == IVORY, axis=-1)), 3 * 54 * 24)

    def test_plan_copy_backup_and_revert(self):
        original = self.root / 'sticker.png'
        self.draw_sheet(original)
        source = original.read_bytes()
        commands = self.cli('--plan', '--verbose', original)
        self.assertIn('PLAN ONLY', commands.stdout)
        self.assertEqual(set(self.root.iterdir()), {original})
        details = self.cli('--copy', '--verbose', original)
        self.assertIn('Starting all', details.stdout)
        self.geometry(self.root / 'sticker-clean.png', 3)
        self.assertEqual(self.cli('--copy', original, ok=False).returncode, 1)
        self.assertEqual(source, original.read_bytes())
        self.cli(original)
        backup = self.root / '.originals' / 'sticker-orig.png'
        self.assertEqual(backup.read_bytes(), source)
        self.cli(original)
        self.assertTrue(backup.with_name('sticker-orig.2.png').is_file())
        self.cli('--revert', '--plan', self.root)
        self.cli('--revert', '--verbose', self.root)
        self.cli('--revert', self.root)
        self.assertEqual(original.read_bytes(), source)
        self.assertFalse(backup.exists())

    def test_individual_stages(self):
        original = self.root / 'sticker.png'
        self.draw_sheet(original)
        for step in ('background', 'strip', 'border', 'separate'):
            with self.subTest(step=step):
                self.cli('--copy', '--step', step, original)
                output = self.root / 'sticker-clean.png'
                with Image.open(output) as im:
                    self.assertEqual(im.size, (616, 352))
                output.unlink()

    def test_warns_about_guided_cuts(self):
        original = self.root / 'touching.png'
        self.draw_sheet(original, joins=True)
        anchors = json.dumps([[.15, .25], [.43, .25], [.34, .71]])
        result = self.cli('--anchors', anchors, '--copy', original)
        self.assertIn('POSSIBLE ARTWORK DAMAGE', result.stdout)
        self.geometry(self.root / 'touching-clean.png', 3)

    def test_preserves_detached_alpha_artwork(self):
        original = self.root / 'detached.png'
        self.draw_sheet(original)
        with Image.open(original) as opened:
            source = opened.copy()
        dot = (250, 88, 30, 255)
        ImageDraw.Draw(source).rectangle((56, 147, 63, 154), fill=dot)
        source.save(original)
        result = self.cli('--copy', original)
        self.assertIn('white bridge', result.stdout)
        output = self.root / 'detached-clean.png'
        self.geometry(output, 3)
        data = np.asarray(Image.open(output).convert('RGBA'))
        self.assertEqual(np.count_nonzero(np.all(data == dot, axis=-1)), 64)


if __name__ == '__main__':
    unittest.main()
