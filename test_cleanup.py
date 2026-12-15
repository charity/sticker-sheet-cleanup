"""Integration tests for the on-disk sticker-sheet CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from border_polish import antialiased_coverage, new_rim_pinholes
from regression import measure
from sheet_cleanup import cleanup_review
from silhouette import stripped_rim_residue, trim_joined_rim_residue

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
        # A smoothed corner can be one pixel shallower than the nominal rim.
        self.assertEqual(qa['nonwhite_rim'][border - 1], 0, qa)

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
        cleaned = original.read_bytes()
        self.assertIn('unchanged', self.cli(original).stdout)
        self.assertEqual(original.read_bytes(), cleaned)
        self.assertFalse(backup.with_name('sticker-orig.2.png').exists())
        original.write_bytes(source)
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
        result = self.cli('--anchors', anchors, '--copy', '--verbose', original)
        self.assertIn('NOTE touching.png: Artwork may have changed near an edge or join', result.stderr)
        self.assertIn('Inspect the result before printing.', result.stderr)
        self.geometry(self.root / 'touching-clean.png', 3)

    def test_white_rim_contact_and_narrow_gaps_are_quiet(self):
        anchors = json.dumps([[.24, .50], [.55, .50]])
        for join in ('gap', 'thin-rim', 'ragged-rim'):
            with self.subTest(join=join):
                source = self.root / f'edges-{join}.png'
                image = Image.new('RGBA', (616, 352))
                draw = ImageDraw.Draw(image)
                width = 9 if join == 'ragged-rim' else 5
                for left, right in ((62, 244), (247, 430)):
                    draw.rectangle((left, 110, right, 240), fill='white')
                    draw.rectangle((left + width, 110 + width, right - width, 240 - width), fill='#354c8f')
                if join == 'thin-rim':
                    draw.line((244, 175, 247, 175), fill='white')
                elif join == 'ragged-rim':
                    draw.rectangle((244, 169, 247, 181), fill='white')
                    draw.line((244, 169, 247, 169), fill=(191, 157, 165, 232))
                image.save(source)

                result = self.cli('--anchors', anchors, '--copy', '--debug', source)
                report = json.loads(source.with_name(f'{source.stem}-report.json').read_text())
                details = report['stages'][-1]['details']
                self.assertEqual(details['separation_artwork_pixels'], 0)
                self.assertEqual(bool(details['separation_seam_pixels']), join != 'gap')
                self.assertEqual(details['separation_seam_pixels'], details['separation_rim_only_pixels'])
                self.assertNotIn('NOTE', result.stderr)

    def test_review_threshold_and_overlapping_counts(self):
        self.assertIsNone(cleanup_review({'source_deep_pixels_omitted': 149}))
        self.assertIsNone(cleanup_review({'separation_pixels': 47}))
        small_cut = cleanup_review({'background': 'source_alpha', 'separation_seam_pixels': 1})
        self.assertIn('separated touching or overlapping stickers', small_cut)
        self.assertIn('Check the sticker count and artwork on both sides of the cut', small_cut)
        self.assertIn('could not confirm a gap', cleanup_review({'separation_inferred_gap': True}))
        note = cleanup_review({'separation_artwork_pixels': 150, 'source_deep_pixels_omitted': 148})
        self.assertIn('(150 pixels flagged)', note)
        self.assertEqual(note.count('Inspect the result'), 1)

    def test_joined_rim_residue_trim_protects_ink_at_the_edge(self):
        rgba = np.zeros((164, 146, 4), dtype=np.uint8)
        rgba[15:149, 17:127] = (38, 83, 170, 253)
        rgba[24:141, 11] = (181, 195, 211, 163)
        rgba[24, 12:17] = (232, 235, 242, 250)
        core = rgba[..., 3] > 0
        trimmed = trim_joined_rim_residue(rgba, core, 24)
        np.testing.assert_array_equal(trimmed[15:149, 17:127], True)
        self.assertFalse(trimmed[24:141, 11].any())

        rgba[65:73, 11] = (16, 16, 16, 253)
        self.assertIs(trim_joined_rim_residue(rgba, core, 24), core)

    def test_strip_residue_removes_thin_pale_strands_in_the_old_rim_area(self):
        rgba = np.zeros((90, 120, 4), dtype=np.uint8)
        rgba[20:75, 25:95] = (38, 83, 170, 253)
        rgba[21:72, 20] = (248, 227, 205, 230)
        rgba[21, 21:25] = (248, 227, 205, 230)
        rgba[22:60, 98] = (38, 83, 170, 253)
        rgba[22, 95:98] = (38, 83, 170, 253)
        vicinity = np.zeros(rgba.shape[:2], dtype=bool)
        vicinity[10:80, 15:102] = True

        residue = stripped_rim_residue(rgba, vicinity)
        self.assertTrue(residue[24:72, 20].all())
        self.assertFalse(residue[22:60, 98].any())
        self.assertFalse(residue[20:75, 25:95].any())

    def test_replaces_thick_and_thin_rims_independently(self):
        source = self.root / 'mixed.png'
        size = (352, 616)
        original = np.zeros((*size, 4), dtype=np.uint8)
        bare = np.zeros_like(original)
        structure = np.ones((3, 3), bool)
        final_white = 0
        for y, x, width in ((42, 35, 12), (42, 265, 0), (195, 142, 1)):
            sticker = np.zeros(size, bool)
            sticker[y:y + 110, x:x + 154] = True
            if width:
                rim = ndi.binary_dilation(sticker, structure, iterations=width)
                original[rim] = 255
                if width > 1:
                    fringe = ndi.binary_dilation(rim, structure) & ~rim
                    original[fringe] = (225, 225, 225, 120)
            bare[sticker] = (32, 91, 190, 255)
            bare[y:y + 10, x + 32:x + 60] = IVORY
            bare[y + 20:y + 31, x + 38:x + 60] = 255
            original[sticker] = bare[sticker]
            final_white += int((ndi.binary_dilation(sticker, structure, iterations=5) & ~sticker).sum())
        final_white += int(np.all(bare == 255, axis=2).sum())
        Image.fromarray(original).save(source)
        output = source.with_name('mixed-clean.png')
        saved = source.read_bytes()

        self.cli('--strip-only', '--copy', source)
        with Image.open(output) as stripped:
            np.testing.assert_array_equal(np.asarray(stripped), bare)
        stripped_bytes = output.read_bytes()
        self.assertIn('unchanged', self.cli('--strip-only', output).stdout)
        self.assertEqual(output.read_bytes(), stripped_bytes)
        self.assertFalse((self.root / '.originals').exists())
        output.unlink()

        anchors = json.dumps([[.18, .25], [.55, .25], [.34, .72]])
        for mode in ((), ('--anchors', anchors)):
            with self.subTest(mode=mode):
                self.cli('--copy', '--debug', *mode, source)
                self.geometry(output, 3)
                with Image.open(output) as cleaned:
                    pixels = np.asarray(cleaned)
                    white = np.all(pixels[..., :3] == 255, axis=2) & (pixels[..., 3] > 0)
                    self.assertLess(abs(int(white.sum()) - final_white), 32)
                    self.assertEqual(int(np.all(pixels == IVORY, axis=2).sum()), 3 * 10 * 28)
                report = json.loads(source.with_name('mixed-report.json').read_text())
                self.assertEqual(len(report['stages'][-1]['details']['replaced_white_borders']), 2)
                output.unlink()
        self.assertEqual(source.read_bytes(), saved)

    def test_polishes_only_ragged_rims_and_redraws_an_exterior_line(self):
        source = self.root / 'borders.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        shadow = (86, 41, 104, 255)
        draw.rectangle((406, 41, 572, 156), fill=shadow)
        for x in (35, 225, 415):
            draw.rectangle((x - 5, 45, x + 148 + 5, 152), fill='white')
            draw.rectangle((x, 50, x + 148, 147), fill='#355682')
            draw.rectangle((x, 50, x + 148, 53), fill='#154639')
        for x in range(52, 163, 4):
            draw.line((x, 42, x, 46), fill='white')
        draw.point((90, 47), fill=(0, 0, 0, 0))
        draw.point((90, 77), fill=(0, 0, 0, 0))
        image.save(source)
        before = np.array(image)

        self.cli('--polish', '--copy', '--debug', source)
        polished_path = source.with_name('borders-clean.png')
        with Image.open(polished_path) as polished:
            actual = np.asarray(polished)
            np.testing.assert_array_equal(actual[:, 200:], before[:, 200:])
            np.testing.assert_array_equal(actual[50:148, 35:184], before[50:148, 35:184])
            np.testing.assert_array_equal(actual[47, 90], [255, 255, 255, 255])
            self.assertGreater(np.count_nonzero((actual[:45, :200, 3] > 0) &
                                                (actual[:45, :200, 3] < 255)), 0)
            self.assertLess(np.count_nonzero(actual[42, :, 3]), np.count_nonzero(before[42, :, 3]))
        details = json.loads(source.with_name('borders-report.json').read_text())['stages'][-1]['details']
        self.assertCountEqual([entry['action'] for entry in details['border_actions']],
                              ['keep', 'polish', 'skip'])
        polished_path.unlink()
        self.cli('--copy', '--debug', source)
        details = json.loads(source.with_name('borders-report.json').read_text())['stages'][-1]['details']
        self.assertCountEqual([entry['action'] for entry in details['border_actions']],
                              ['keep', 'polish', 'redraw'])
        self.geometry(polished_path, 3)
        with Image.open(polished_path) as cleaned:
            actual = np.asarray(cleaned)
            self.assertFalse(np.all(actual == shadow, axis=2).any())
            np.testing.assert_array_equal(actual[50:148, 415:564], before[50:148, 415:564])

    def test_measure_border_reports_mixed_widths_without_writing_files(self):
        source = self.root / 'mixed.png'
        image = Image.new('RGBA', (320, 160))
        draw = ImageDraw.Draw(image)
        for left, width in ((20, 4), (170, 8)):
            draw.rectangle((left, 20, left + 119, 139), fill='white')
            draw.rectangle((left + width, 20 + width, left + 119 - width, 139 - width),
                           fill='#355682')
        image.save(source)
        bare = self.root / 'bare.png'
        image = Image.new('RGBA', image.size)
        ImageDraw.Draw(image).rectangle((20, 20, 139, 139), fill='#355682')
        image.save(bare)
        saved = {path: path.read_bytes() for path in self.root.iterdir()}

        result = self.cli('--measure-border', self.root)
        self.assertIn('mixed.png — about', result.stdout)
        self.assertIn('most edges 4–8 px', result.stdout)
        self.assertIn('across 2 rim(s)', result.stdout)
        self.assertIn('bare.png — no measurable white rim', result.stdout)
        for alias in ('--measure-borders', '--measure', '--check-borders', '--check'):
            with self.subTest(alias=alias):
                self.assertEqual(self.cli(alias, self.root).stdout, result.stdout)
        self.assertEqual({path: path.read_bytes() for path in self.root.iterdir()}, saved)

    def test_polishes_already_antialiased_steps_on_wide_stickers(self):
        source = self.root / 'wide.png'
        shape = Image.new('L', (450, 170))
        draw = ImageDraw.Draw(shape)
        draw.rounded_rectangle((20, 30, 429, 139), radius=40, fill=255)
        draw.rectangle((160, 28, 175, 30), fill=255)
        alpha = antialiased_coverage(np.asarray(shape) > 0)
        art = Image.new('L', shape.size)
        ImageDraw.Draw(art).rounded_rectangle((25, 35, 424, 134), radius=35, fill=255)
        artwork = np.asarray(art) > 0
        before = np.zeros(alpha.shape + (4,), dtype=np.uint8)
        before[alpha > 0, :3] = 255
        before[..., 3] = alpha
        before[artwork] = (44, 67, 101, 255)
        Image.fromarray(before).save(source)

        self.cli('--polish', source)
        with Image.open(source) as image:
            polished = np.asarray(image)
            self.assertEqual(image.size, shape.size)
        self.assertGreater(before[28, 167, 3], 0)
        self.assertEqual(polished[28, 167, 3], 0)
        np.testing.assert_array_equal(polished[artwork], before[artwork])
        self.assertEqual(ndi.label(polished[..., 3] > 0)[1], 1)
        saved = source.read_bytes()
        self.cli('--polish', source)
        self.assertEqual(source.read_bytes(), saved)

    def test_replaces_cream_rim_and_preserves_inner_keyline(self):
        original = self.root / 'cream.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        cream = (251, 246, 234, 255)
        keyline = (18, 34, 29, 255)
        draw.rectangle((37, 43, 224, 166), fill=cream)
        draw.rectangle((46, 52, 215, 157), fill=keyline)
        draw.rectangle((49, 55, 212, 154), fill='#169477')
        draw.rectangle((280, 55, 459, 162), fill=cream)
        draw.rectangle((332, 79, 413, 133), fill=keyline)
        image.save(original)

        self.cli('--copy', '--debug', original)
        with Image.open(original.with_name('cream-clean.png')) as cleaned:
            actual = np.array(cleaned)
        self.geometry(original.with_name('cream-clean.png'), 2)
        np.testing.assert_array_equal(actual[52:158, 46:216], np.array(image)[52:158, 46:216])
        np.testing.assert_array_equal(actual[55:163, 280:460], np.array(image)[55:163, 280:460])
        self.assertFalse(np.all(actual[:, :240] == cream, axis=2).any())
        report = json.loads(original.with_name('cream-report.json').read_text())
        self.assertEqual(len(report['stages'][-1]['details']['replaced_white_borders']), 1)

    def test_redraw_preserves_thin_contours_and_openings_at_translucent_joins(self):
        source = self.root / 'translucent-join.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        for x in (55, 274):
            draw.rounded_rectangle((x, 65, x + 165, 253), radius=27, fill=(157, 151, 154, 160))
            draw.rounded_rectangle((x + 1, 66, x + 164, 252), radius=26, fill='white')
            draw.rounded_rectangle((x + 6, 71, x + 159, 247), radius=21, fill='#124981')
            draw.ellipse((x + 31, 104, x + 60, 133), fill=IVORY)
            draw.ellipse((x + 74, 194, x + 82, 201), fill=(0, 0, 0, 0))
        draw.line((221, 150, 273, 150), fill=(242, 242, 242, 64))
        image.save(source)

        self.cli('--debug', source)
        self.geometry(source, 2)
        with Image.open(source) as cleaned:
            pixels = np.array(cleaned)
        self.assertFalse(pixels[150, 221:274, 3].any())
        self.assertEqual(pixels[65, 136, :3].tolist(), [255, 255, 255])
        np.testing.assert_array_equal(pixels[104:134, 85:116], np.asarray(image)[104:134, 85:116])
        np.testing.assert_array_equal(pixels[194:202, 129:138, 3], np.asarray(image)[194:202, 129:138, 3])
        report = json.loads(source.with_name('translucent-join-report.json').read_text())
        actions = report['stages'][-1]['details']['border_actions']
        self.assertTrue(all(action['reason'] == 'redrawn on existing thin die-cut contour' for action in actions))
        self.assertIn('unchanged', self.cli(source).stdout)

    def test_keeps_original_openings_when_filling_new_rim_slits(self):
        tile = np.zeros((30, 30, 4), dtype=np.uint8)
        tile[3:27, 3:27] = 255
        tile[10:15, 5] = 0
        tile[12:16, 12:16] = 0
        tile[19:21, 20:22] = 0
        source_alpha = tile[..., 3].copy()
        source_alpha[10:15, 3:5] = 0  # The rebuild closes the end of a slit.
        source_alpha[19:21, 20:22] = 255
        fill = new_rim_pinholes(tile, source_alpha, np.zeros(tile.shape[:2], dtype=bool), 5)
        self.assertTrue(fill[10:15, 5].all())
        self.assertFalse(fill[12:16, 12:16].any())
        self.assertTrue(fill[19:21, 20:22].all())

    def test_open_colored_ribbon_keeps_the_paper_and_artwork_inside(self):
        original = self.root / 'open-ribbon.png'
        paper = (250, 246, 236)
        blue = (25, 78, 179)
        ink = (18, 18, 18)
        image = Image.new('RGB', (700, 400), paper)
        draw = ImageDraw.Draw(image)
        draw.line([(143, 300), (41, 300), (41, 48), (293, 48),
                   (293, 300), (200, 300)], fill=blue, width=16, joint='curve')
        draw.ellipse((105, 115, 227, 224), fill=ink)
        draw.rectangle((376, 53, 651, 315), outline=blue, width=16)
        image.save(original)

        run = self.cli('--copy', '--debug', original)
        self.assertIn('reconstructed some pale edges', run.stderr)
        output = original.with_name('open-ribbon-clean.png')
        self.geometry(output, 2)
        with Image.open(output) as cleaned:
            pixels = np.asarray(cleaned)
            np.testing.assert_array_equal(pixels[95, 128], (*paper, 255))
            np.testing.assert_array_equal(pixels[165, 165], (*ink, 255))
        report = json.loads(original.with_name('open-ribbon-report.json').read_text())
        self.assertEqual(report['stages'][-1]['details']['recovered_open_ribbons'], 1)

    def test_redraws_rim_shared_with_a_detached_colored_ornament(self):
        original = self.root / 'ornament.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        pink = (230, 45, 135, 255)
        draw.rectangle((30, 34, 212, 182), fill='white')
        draw.rectangle((40, 44, 202, 172), fill='#425894')
        draw.rectangle((190, 24, 225, 66), fill='white')
        draw.rectangle((208, 34, 218, 49), fill=pink)
        draw.rectangle((266, 38, 435, 186), fill='#376687')
        image.save(original)

        self.cli('--copy', '--debug', original)
        output = original.with_name('ornament-clean.png')
        self.geometry(output, 2)
        before, after = np.asarray(image), np.asarray(Image.open(output))
        self.assertEqual(np.all(after == pink, axis=2).sum(), np.all(before == pink, axis=2).sum())
        self.assertEqual(after[34, 80, 3], 0)
        report = json.loads(original.with_name('ornament-report.json').read_text())
        self.assertEqual(report['stages'][-1]['details']['bridged_fragments'], 1)

    def test_removes_baked_cream_halo_without_removing_paper_inside_the_ribbon(self):
        original = self.root / 'baked-paper.png'
        matte = (251, 244, 231)
        halo = (253, 234, 211)
        purple = (93, 73, 165)
        cream = (249, 233, 209)
        image = Image.new('RGB', (616, 352), matte)
        draw = ImageDraw.Draw(image)
        for x in (48, 320):
            draw.rectangle((x - 11, 55, x + 199, 275), fill=halo)
            draw.rectangle((x + 24, 51, x + 45, 62), fill=halo)
            draw.rectangle((x, 66, x + 188, 264), fill=purple)
            draw.rectangle((x + 11, 77, x + 177, 253), fill=cream)
            draw.ellipse((x + 98, 128, x + 145, 183), fill='#202020')
        image.save(original)

        run = self.cli('--copy', '--debug', original)
        self.assertIn('trimmed an inferred cream halo', run.stderr)
        output = original.with_name('baked-paper-clean.png')
        self.geometry(output, 2)
        with Image.open(output) as cleaned:
            actual = np.asarray(cleaned)
            np.testing.assert_array_equal(actual[66:265, 48:237, :3], np.asarray(image)[66:265, 48:237])
            self.assertEqual(actual[51, 80, 3], 0)
        report = json.loads(original.with_name('baked-paper-report.json').read_text())
        self.assertTrue(all(rim.get('baked_paper_pixels') for rim in report['stages'][-1]['details']['replaced_white_borders']))

    def test_cleanup_only_removes_exterior_fringe(self):
        original = self.root / 'fringe.png'
        image = Image.new('RGBA', (240, 120))
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 25, 110, 100), fill='#101b37')
        draw.rectangle((35, 43, 95, 83), fill=IVORY)
        draw.rectangle((55, 60, 75, 67), fill='#ffffff')
        draw.rectangle((32, 57, 32, 63), fill=(0, 0, 0, 0))
        draw.rectangle((33, 57, 34, 63), fill='white')
        draw.rectangle((146, 27, 221, 89), fill='white')
        draw.rectangle((151, 32, 216, 84), fill='#233654')
        expected = np.array(image)
        draw.rectangle((28, 22, 47, 24), fill=(230, 230, 235, 220))
        draw.rectangle((84, 19, 88, 20), fill='white')
        image.save(original)
        saved = original.read_bytes()
        result = self.cli('--cleanup', '--copy', '--debug', original)
        self.assertEqual(result.stdout, 'OK fringe.png\n')
        self.assertEqual(result.stderr, '')
        self.assertEqual(original.read_bytes(), saved)
        output = original.with_name('fringe-clean.png')
        with Image.open(output) as cleaned:
            np.testing.assert_array_equal(np.asarray(cleaned), expected)
        report = json.loads(original.with_name('fringe-report.json').read_text())
        self.assertEqual(report['stages'][0]['details']['white_fringe_pixels_removed'], 70)
        self.cli('--step', 'cleanup', '--copy', output)
        with Image.open(output.with_name('fringe-clean-clean.png')) as repeated:
            np.testing.assert_array_equal(np.asarray(repeated), expected)

    def test_cleanup_requires_transparency(self):
        original = self.root / 'opaque.png'
        Image.new('RGB', (40, 40), 'white').save(original)
        before = original.read_bytes()
        result = self.cli('--cleanup', original, ok=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn('needs a transparent PNG', result.stderr)
        self.assertEqual(original.read_bytes(), before)
        self.assertFalse((self.root / '.originals').exists())

    def test_keeps_small_bordered_plates_as_independent_stickers(self):
        for touching in (False, True):
            with self.subTest(touching=touching):
                source = self.root / f'plate-{touching}.png'
                image = Image.new('RGBA', (896, 512))
                draw = ImageDraw.Draw(image)
                plate = (51, 49, 218, 104)
                shapes = ((25, 116, 242, 280), (322, 70, 549, 270), (621, 70, 850, 270),
                          (145, 304, 380, 482), (480, 304, 715, 482), plate)
                for x, y, right, bottom in shapes:
                    draw.rounded_rectangle((x, y, right, bottom), 12, fill='white')
                    draw.rounded_rectangle((x + 5, y + 5, right - 5, bottom - 5), 7, fill='#354c8f')
                if touching:
                    draw.rectangle((102, 104, 166, 116), fill='white')
                image.save(source)

                self.cli('--copy', '--debug', source)
                self.geometry(source.with_name(f'{source.stem}-clean.png'), 6, border=4)
                report = json.loads(source.with_name(f'{source.stem}-report.json').read_text())
                details = report['stages'][-1]['details']
                self.assertEqual(details['bridge_pixels'], 0)
                self.assertTrue(details['retained_artwork_rgba_preserved'])

    def test_full_cleanup_replaces_a_tinted_rim_and_drops_a_margin_line(self):
        source = self.root / 'tinted.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        draw.line((4, 0, 608, 0), fill='#729637', width=2)
        tint = (248, 224, 198, 255)
        artwork = (13, 98, 141, 255)
        draw.rounded_rectangle((25, 40, 280, 310), radius=25, fill=tint)
        draw.rounded_rectangle((35, 50, 270, 300), radius=15, fill=artwork)
        image.save(source)

        result = self.cli('--copy', '--debug', source)
        self.assertIn('converted suspected non-white die-cut borders', result.stderr)
        report = json.loads(source.with_name('tinted-report.json').read_text())['stages'][-1]['details']
        self.assertGreater(report['stray_margin_line_pixels_removed'], 0)
        self.assertEqual(report['bridge_pixels'], 0)
        self.assertTrue(report['retained_artwork_rgba_preserved'])
        output = source.with_name('tinted-clean.png')
        self.geometry(output, 1)
        with Image.open(output) as cleaned:
            self.assertFalse(np.all(np.asarray(cleaned) == tint, axis=2).any())

    def test_full_cleanup_finds_a_second_rim_on_some_stickers(self):
        source = self.root / 'mixed-rims.png'
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        tint = (249, 239, 225, 255)
        ribbon = (178, 80, 116, 255)
        positions = ((15, 25), (235, 25), (455, 25), (675, 25),
                     (100, 280), (340, 280), (580, 280))
        for index, (x, y) in enumerate(positions):
            draw.rectangle((x, y, x + 190, y + 190), fill='white')
            if index < 3:
                draw.rectangle((x + 5, y + 5, x + 185, y + 185), fill=tint)
                draw.rectangle((x + 13, y + 13, x + 177, y + 177), fill=ribbon)
                draw.rectangle((x + 36, y + 36, x + 154, y + 154), fill='#1d5678')
            else:
                draw.rectangle((x + 5, y + 5, x + 185, y + 185), fill='#1d5678')
        image.save(source)

        result = self.cli('--copy', source)
        self.assertIn('non-white die-cut borders on 3 sticker(s)', result.stderr)
        with Image.open(source.with_name('mixed-rims-clean.png')) as cleaned:
            before, after = np.asarray(image), np.asarray(cleaned)
            self.assertFalse(np.all(after == tint, axis=2).any())
            mask = np.all(before == ribbon, axis=2)
            np.testing.assert_array_equal(after[mask], before[mask])
            self.assertEqual(ndi.label(after[..., 3] > 0)[1], 7)

    def test_replaces_off_white_rim_even_under_a_finished_white_rim(self):
        keyline = (20, 18, 22, 255)
        off_white = (245, 240, 233, 255)
        for outer_width in (0, 5):
            with self.subTest(outer_width=outer_width):
                source = self.root / f'off-white-{outer_width}.png'
                image = Image.new('RGBA', (616, 352))
                draw = ImageDraw.Draw(image)
                draw.rectangle((40 - outer_width, 45 - outer_width,
                                265 + outer_width, 290 + outer_width), fill='white')
                draw.rectangle((40, 45, 265, 290), fill=off_white)
                draw.rectangle((42, 47, 263, 288), fill=keyline)
                draw.rectangle((46, 51, 259, 284), fill=IVORY)
                before = np.array(image)
                before[..., 3] = antialiased_coverage(before[..., 3] > 0)
                before[(before[..., 3] > 0) & np.all(before[..., :3] == 0, axis=2), :3] = 255
                Image.fromarray(before).save(source)

                self.cli(source)
                with Image.open(source) as cleaned:
                    after = np.array(cleaned)
                self.geometry(source, 1)
                self.assertFalse(np.all(after == off_white, axis=2).any())
                np.testing.assert_array_equal(after[47:289, 42:264], before[47:289, 42:264])
                self.assertEqual(after[41, 150, 3], 0)
                self.assertIn('unchanged', self.cli(source).stdout)

    def test_replaces_white_dark_white_rim_and_attached_tail(self):
        source = self.root / 'layered.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        exterior_ink = (82, 82, 82, 255)
        draw.ellipse((40, 35, 315, 310), fill='white')
        draw.line(((266, 70), (304, 57), (348, 47), (400, 45)), fill='white', width=5)
        draw.ellipse((44, 39, 311, 306), fill=exterior_ink)
        draw.ellipse((45, 40, 310, 305), fill=(249, 242, 226, 255))
        draw.ellipse((50, 45, 305, 300), fill='#16141a')
        draw.ellipse((55, 50, 300, 295), fill='#7b198b')
        draw.ellipse((126, 104, 224, 215), fill=IVORY)
        image.save(source)

        self.cli('--debug', source)
        self.geometry(source, 1)
        with Image.open(source) as cleaned:
            after = np.array(cleaned)
        self.assertFalse(np.all(after == exterior_ink, axis=2).any())
        self.assertFalse(after[:, 325:, 3].any())
        np.testing.assert_array_equal(after[85:255, 103:251], np.asarray(image)[85:255, 103:251])
        details = json.loads(source.with_name('layered-report.json').read_text())['stages'][-1]['details']
        self.assertGreater(details['replaced_white_borders'][0]['layered_rim_pixels'], 0)
        self.assertIn('unchanged', self.cli(source).stdout)

    def test_rebuilds_locally_ragged_white_rims_and_cream_beneath_white(self):
        for cream_band in (False, True):
            with self.subTest(cream_band=cream_band):
                source = self.root / f'rim-{cream_band}.png'
                image = Image.new('RGBA', (616, 352))
                draw = ImageDraw.Draw(image)
                cream = (248, 239, 223, 255)
                pad = 5 if cream_band else 0
                draw.rectangle((45-pad, 45-pad, 264+pad, 284+pad), fill='white')
                if cream_band:
                    draw.rectangle((45, 45, 264, 284), fill=cream)
                else:
                    draw.rectangle((143, 40, 168, 45), fill='white')
                draw.rectangle((50, 50, 259, 279), fill='#182129')
                draw.rectangle((55, 55, 254, 274), fill='#ba185a')
                before = np.array(image)
                shape = before[..., 3] > 0
                before[..., 3] = antialiased_coverage(shape)
                before[~shape & (before[..., 3] > 0), :3] = 255
                Image.fromarray(before).save(source)

                self.cli(source)
                self.geometry(source, 1)
                with Image.open(source) as cleaned:
                    after = np.array(cleaned)
                self.assertFalse(np.all(after == cream, axis=2).any())
                self.assertFalse(after[:44, :, 3].any())
                np.testing.assert_array_equal(after[50:280, 50:260], before[50:280, 50:260])
                self.assertIn('unchanged', self.cli(source).stdout)

    def test_strip_only_removes_a_yellow_cream_rim_beneath_white(self):
        source = self.root / 'strip-cream.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        cream = (251, 241, 201, 255)
        draw.rectangle((36, 36, 273, 293), fill='white')
        draw.rectangle((41, 41, 268, 288), fill=cream)
        draw.rectangle((50, 50, 259, 279), fill='#182129')
        draw.rectangle((55, 55, 254, 274), fill=cream)
        image.save(source)

        result = self.cli('--strip-only', source)
        self.assertIn('non-white die-cut borders on 1 sticker(s)', result.stderr)
        with Image.open(source) as stripped:
            actual = np.array(stripped)
        expected = np.array(image)
        expected[:50] = expected[280:] = 0
        expected[:, :50] = expected[:, 260:] = 0
        np.testing.assert_array_equal(actual, expected)
        self.assertIn('unchanged', self.cli('--strip-only', source).stdout)

    def test_full_cleanup_replaces_cream_rim_around_a_colored_ribbon(self):
        source = self.root / 'ribbon-rim.png'
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        cream = (249, 235, 215, 255)
        draw.rectangle((38, 38, 535, 448), fill='white')
        draw.rectangle((43, 43, 530, 443), fill='#aaa098')
        draw.rectangle((44, 44, 529, 442), fill=cream)
        draw.rectangle((54, 54, 519, 432), fill='#ce3564')
        draw.rectangle((54, 133, 311, 233), fill=cream)
        image.save(source)

        self.cli('--debug', source)
        self.geometry(source, 1)
        report = json.loads(source.with_name('ribbon-rim-report.json').read_text())
        rim, = report['stages'][-1]['details']['replaced_white_borders']
        self.assertGreater(rim['tinted_rim_pixels'], 10_000)
        with Image.open(source) as cleaned:
            np.testing.assert_array_equal(np.asarray(cleaned)[55:432, 57:519],
                                          np.asarray(image)[55:432, 57:519])
        self.assertIn('unchanged', self.cli(source).stdout)

    def test_polish_only_keeps_artwork_positions_when_weak_alpha_links_rims(self):
        source = self.root / 'fringe.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        draw.line((280, 180, 330, 180), fill=(215, 204, 212, 28))
        art = (24, 94, 165, 255)
        for left in (30, 330):
            draw.rounded_rectangle((left, 50, left + 250, 310), radius=35, fill='white')
            draw.rounded_rectangle((left + 5, 55, left + 245, 305), radius=30, fill=art)
        image.save(source)

        self.cli('--polish-only', '--copy', source)
        before = np.asarray(image)
        with Image.open(source.with_name('fringe-clean.png')) as polished:
            after = np.asarray(polished)
        np.testing.assert_array_equal(before[np.all(before == art, axis=2)],
                                      after[np.all(before == art, axis=2)])
        self.assertEqual(after[180, 300, 3], 0)
        self.assertEqual(ndi.label(after[..., 3] > 0)[1], 2)

    def test_full_cleanup_splits_two_full_size_stickers_with_a_narrow_join(self):
        source = self.root / 'joined-pair.png'
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        colors = ('#206772', '#481d71')
        for y in (45, 270):
            for index, x in enumerate((45, 223, 445, 667)):
                draw.rounded_rectangle((x, y, x + 175, y + 165), radius=12, fill='white')
                draw.rounded_rectangle((x + 5, y + 5, x + 170, y + 160), radius=7, fill=colors[index % 2])
        draw.rectangle((220, 110, 223, 141), fill='white')
        image.save(source)

        self.cli('--copy', '--debug', source)
        self.geometry(source.with_name('joined-pair-clean.png'), 8, border=4)
        report = json.loads(source.with_name('joined-pair-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertGreater(details['separation_seam_pixels'], 0)
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertTrue(details['retained_artwork_rgba_preserved'])

    def test_opaque_split_preserves_artwork_excluded_by_color_seeds(self):
        source = self.root / 'joined-on-white.png'
        image = Image.new('RGB', (616, 352), 'white')
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 55, 240, 268), radius=22, fill='#326ca1')
        draw.rounded_rectangle((273, 55, 480, 268), radius=22, fill='#a42b67')
        draw.rectangle((235, 156, 278, 162), fill='#111111')
        gray = (165, 165, 165)
        draw.rectangle((15, 116, 50, 188), fill=gray)
        image.save(source)

        self.cli('--copy', '--debug', source)
        output = source.with_name('joined-on-white-clean.png')
        self.geometry(output, 2, border=4)
        details = json.loads(source.with_name('joined-on-white-report.json').read_text())['stages'][-1]['details']
        self.assertTrue(details['separation_inferred_gap'])
        self.assertGreater(details['recovered_foreground_pixels'], 2_000)
        with Image.open(output) as cleaned:
            gray_pixels = np.all(np.asarray(cleaned) == (*gray, 255), axis=2)
            self.assertEqual(gray_pixels.sum(), 36 * 73)

    def test_full_cleanup_accepts_one_sticker_that_spans_the_canvas(self):
        for mode in ('RGB', 'RGBA'):
            with self.subTest(mode=mode):
                source = self.root / f'one-{mode}.png'
                image = Image.new(mode, (448, 256), 'white' if mode == 'RGB' else (0, 0, 0, 0))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((8, 8, 439, 247), radius=24, fill='#355682')
                center = (222, 122)
                draw.rectangle((140, 65, 295, 185), fill=IVORY)
                image.save(source)

                self.cli('--copy', source)
                output = source.with_name(f'{source.stem}-clean.png')
                self.geometry(output, 1, border=4)
                with Image.open(output) as cleaned:
                    self.assertEqual(cleaned.getpixel(center), IVORY)

    def test_preserves_detached_alpha_artwork(self):
        original = self.root / 'detached.png'
        self.draw_sheet(original)
        with Image.open(original) as opened:
            source = opened.copy()
        dot = (250, 88, 30, 255)
        draw = ImageDraw.Draw(source)
        draw.rectangle((56, 147, 63, 154), fill=dot)
        scrap = (243, 240, 232, 234)
        draw.line((80, 156, 136, 156), fill=scrap)
        source.save(original)
        result = self.cli('--copy', original)
        self.assertEqual(result.stdout, 'OK detached.png\n')
        self.assertEqual(result.stderr, '')
        output = self.root / 'detached-clean.png'
        self.geometry(output, 3)
        data = np.asarray(Image.open(output).convert('RGBA'))
        self.assertEqual(np.count_nonzero(np.all(data == dot, axis=-1)), 64)
        self.assertFalse(np.all(data == scrap, axis=-1).any())


if __name__ == '__main__':
    unittest.main()
