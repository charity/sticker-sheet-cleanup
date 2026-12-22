"""Integration tests for the on-disk sticker-sheet CLI."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from border_polish import antialiased_coverage, new_rim_pinholes
from regression import measure
from sheet_cleanup import arrange, cleanup_review, execute_pipeline, run_stage
from silhouette import (exterior_rim_only, find_silhouettes, recover_curved_checkerboard_edges,
                        recover_straight_checkerboard_edges, remove_checkerboard_projections,
                        split_baked_dark_gutters, strip_neutral_rim_from_tinted_paper,
                        strip_owner_rims, strip_partial_pale_rim, strip_uniform_alpha_rim,
                        stripped_rim_residue, trim_joined_rim_residue)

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

    def test_pale_checkerboard_keeps_cream_panels_and_their_ink(self):
        source = self.root / 'pale-checker.png'
        y, x = np.ogrid[:352, :616]
        gray = np.where((x // 13 + y // 13) % 2, 253, 243).astype(np.uint8)
        image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
        draw = ImageDraw.Draw(image)
        ink = (18, 20, 23)
        cream = (249, 245, 239)
        for left in (35, 335):
            draw.rectangle((left, 53, left + 230, 281), fill=cream)
            draw.rectangle((left, 222, left + 230, 281), fill='#e60043')
            draw.rectangle((left + 38, 90, left + 171, 136), fill=ink)
        image.save(source)

        self.cli('--copy', source)
        output = self.root / 'pale-checker-clean.png'
        self.geometry(output, 2)
        with Image.open(output) as result:
            data = np.asarray(result)[..., :3]
            self.assertEqual(np.count_nonzero(np.all(data == ink, axis=-1)), 2 * 134 * 47)
            self.assertGreater(np.count_nonzero(np.all(data == cream, axis=-1)), 60_000)

    def test_checkerboard_cleanup_preserves_white_paper_with_fine_ink_at_the_edge(self):
        y, x = np.ogrid[:300, :512]
        gray = np.where((x // 21 + y // 21) % 2, 254, 235).astype(np.uint8)
        image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
        ink = (40, 40, 40)
        draw = ImageDraw.Draw(image)
        for left in (30, 282):
            draw.rectangle((left, 45, left + 194, 257), fill=(248, 245, 239))
            draw.rectangle((left, 215, left + 194, 257), fill='#ed0054')
            draw.rectangle((left + 84, 44, left + 193, 135), fill='white')
            for column in range(left + 89, left + 191, 5):
                for row in range(48, 134, 4):
                    draw.point((column, row), fill=ink)

        for step in ('background', 'strip', 'cleanup'):
            image, _ = run_stage(image, step)
            with self.subTest(step=step):
                rgba = np.asarray(image)
                np.testing.assert_array_equal(rgba[52, 119], (*ink, 255))
                np.testing.assert_array_equal(rgba[68, 120], (255, 255, 255, 255))
                np.testing.assert_array_equal(rgba[90, 256], (0, 0, 0, 0))

    def test_full_cleanup_makes_background_transparent_before_working_on_rims(self):
        y, x = np.ogrid[:180, :315]
        gray = np.where((x // 12 + y // 12) % 2, 253, 243).astype(np.uint8)
        image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
        cream = (249, 245, 239, 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((25, 32, 135, 144), fill=cream[:3])
        draw.rectangle((185, 32, 285, 144), fill=cream[:3])
        draw.rectangle((25, 118, 135, 144), fill='#e60043')
        draw.rectangle((185, 118, 285, 144), fill='#007944')

        checkpoints = []

        def check_background(rgba, stage):
            np.testing.assert_array_equal(rgba[90, 160], (0, 0, 0, 0))
            np.testing.assert_array_equal(rgba[55, 80], cream)
            checkpoints.append(stage)

        def strip(rgba, *args, **kwargs):
            check_background(rgba, 'strip old rims')
            return strip_owner_rims(rgba, *args, **kwargs)

        def render(rgba, *args, **kwargs):
            check_background(rgba, 'render new rims')
            return arrange(rgba, *args, **kwargs)

        with patch('silhouette.strip_owner_rims', side_effect=strip), patch('sheet_cleanup.arrange', side_effect=render):
            result, _ = execute_pipeline(image, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertEqual(checkpoints, ['strip old rims', 'render new rims'])
        self.assertEqual(ndi.label(np.asarray(result)[..., 3] > 0, np.ones((3, 3)))[1], 2)

    def test_checker_projection_requires_both_shades_and_keeps_printed_paper(self):
        y, x = np.ogrid[:210, :310]
        gray = np.where((x // 12 + y // 12) % 2, 253, 243).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        artwork = np.zeros(gray.shape, dtype=bool)
        artwork[60:164, 43:242] = True
        artwork[53:60, 140:148] = True
        rgb[artwork] = (249, 246, 241)
        mask = artwork.copy()
        mask[53:60, 68:76] = True

        cleaned = remove_checkerboard_projections(rgb, mask)
        self.assertFalse(cleaned[53:58, 68:76].any())
        self.assertTrue(cleaned[artwork].all())
        self.assertFalse((cleaned & ~mask).any())

        with self.assertRaisesRegex(ValueError, 'Run --background-only first'):
            run_stage(Image.fromarray(rgb), 'border')

    def test_background_clears_misaligned_checks_next_to_pale_artwork(self):
        y, x = np.ogrid[:240, :320]
        phase = ((x // 20 + y // 20) % 2 == 1) ^ ((x >= 160) & (y >= 120))
        gray = np.where(phase, 254, 237).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        paper = np.zeros(gray.shape, dtype=bool)
        paper[85:184, 50:112] = True
        paper[77:85, 55:62] = True
        rgb[paper] = (249, 244, 227)
        rgb[120:165, 60:100] = (19, 48, 120)
        provisional = paper.copy()
        provisional[75:85, 93:106] = True

        repaired = remove_checkerboard_projections(rgb, provisional)
        self.assertTrue(repaired[paper].all())
        self.assertFalse(repaired[75:82, 93:106].any())
        background, details = run_stage(Image.fromarray(rgb), 'background')
        self.assertEqual(details['background'], 'pale_checkerboard')
        rgba = np.asarray(background)
        np.testing.assert_array_equal(rgba[paper, :3], rgb[paper])
        self.assertTrue(np.all(rgba[paper, 3] == 255))
        self.assertFalse(rgba[~paper].any())

    def test_white_matte_keeps_bright_bands_and_their_print_connected(self):
        paper = Image.new('L', (490, 280))
        draw = ImageDraw.Draw(paper)
        for x in (20, 180):
            draw.ellipse((x, 55, x + 126, 218), fill=255)
        draw.polygon([(340, 95), (400, 55), (467, 95), (453, 133), (470, 153),
                      (455, 200), (399, 218), (350, 195), (358, 140)], fill=255)
        silhouette = np.asarray(paper) > 0
        y, x = np.ogrid[:280, :490]
        band = silhouette & (y >= 110) & (y < 165)
        for matte, white in ((248, 253), (244, 251)):
            with self.subTest(matte=matte):
                rgb = np.full((*silhouette.shape, 3), matte, dtype=np.uint8)
                rgb[silhouette & (y < 110)] = (0, 105, 200)
                rgb[silhouette & (y >= 165)] = (235, 0, 75)
                rgb[band] = white
                rgb[124:150, 72:83] = (8, 8, 8)
                source = Image.fromarray(rgb)

                background, _ = run_stage(source, 'background')
                masked = np.asarray(background)
                self.assertEqual(masked[130, 75].tolist(), [8, 8, 8, 255])
                self.assertEqual(masked[130, 90].tolist(), [white, white, white, 255])
                self.assertFalse(masked[130, 160].any())
                self.assertEqual(ndi.label(masked[..., 3] > 0, np.ones((3, 3)))[1], 3)
                clean, report = execute_pipeline(source, ['all'], 5, 5, 24, None, lambda _: None)
                details = report['stages'][-1]['details']
                self.assertEqual(details['separated_components'], 3)
                self.assertEqual(details['separation_seam_pixels'], 0)
                _, rerun = execute_pipeline(clean, ['all'], 5, 5, 24, None, lambda _: None)
                self.assertTrue(rerun['unchanged'])

    def test_cleanup_does_not_grow_a_finished_rim_around_low_alpha_artwork(self):
        rgba = np.zeros((280, 490, 4), dtype=np.uint8)
        for x in (30, 260):
            rgba[42:227, x:x + 188] = (255, 255, 255, 255)
            rgba[47:222, x + 5:x + 183] = (0, 105, 200, 255)
            rgba[130:222, x + 5:x + 183] = (249, 242, 233, 255)
            rgba[149:156, x + 45:x + 85] = (8, 8, 8, 117)
            rgba[167:171, x + 49:x + 73] = 0
        clean = Image.fromarray(rgba)

        for _ in range(3):
            clean, report = execute_pipeline(clean, ['all'], 5, 5, 24, None, lambda _: None)
            self.assertTrue(report['unchanged'])
            self.assertEqual(report['stages'][-1]['details']['separated_components'], 2)
            np.testing.assert_array_equal(np.asarray(clean), rgba)

    def test_completed_pass_is_reused_only_for_same_png_pixels_and_settings(self):
        source = self.root / 'repeat.png'
        self.draw_sheet(source)
        self.cli(source)
        saved = source.read_bytes()
        self.assertIn('already cleaned with these settings', self.cli('--verbose', source).stdout)
        self.assertEqual(source.read_bytes(), saved)

        with Image.open(source) as result:
            edited = result.copy()
            edited.putpixel((0, 0), (1, 0, 0, 0))
            _, changed = execute_pipeline(edited, ['all'], 5, 5, 24, None, lambda _: None)
            _, resized_rim = execute_pipeline(result, ['all'], 6, 5, 24, None, lambda _: None)
        for report in (changed, resized_rim):
            self.assertEqual(report['stages'][0]['stage'], 'background')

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

    def test_plan_explains_order_and_prints_runnable_commands(self):
        source = self.root / "a friend's sheet.png"
        self.draw_sheet(source)
        original = source.read_bytes()
        preview = self.cli('--plan', source).stdout
        flags = ('--background-only', '--strip-only', '--cleanup', '--separate-only',
                 '--border-only', '--polish-only')
        executable = Path(sys.executable)
        prefix = shlex.quote(str(executable.relative_to(Path.cwd()) if executable.is_relative_to(Path.cwd())
                                 else executable))
        commands = [shlex.split(line.strip()) for line in preview.splitlines()
                    if line.strip().startswith(prefix + ' ')]
        self.assertEqual([command[2] for command in commands[1:]], list(flags))
        self.assertEqual(Path(commands[1][-1]).resolve(), source.resolve())
        working_copy = source.with_name(source.stem + '-clean.png')
        self.assertTrue(all(Path(command[-1]).resolve() == working_copy.resolve() for command in commands[2:]))
        self.assertEqual(set(self.root.iterdir()), {source})
        subprocess.run(commands[1], capture_output=True, text=True, check=True, timeout=45)
        self.assertTrue(working_copy.is_file())
        self.assertEqual(source.read_bytes(), original)
        reference = self.cli('--plan').stdout
        self.assertIn('sheet.png', reference)
        self.assertIn('--polish-only', reference)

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

    def test_default_rebuilds_a_white_rim_over_a_pale_tab(self):
        original = self.root / 'pale-tabs.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        tab = (210, 207, 202, 255)
        for left in (24, 324):
            draw.rounded_rectangle((left, 30, left + 245, 300), radius=30, fill='white')
            draw.rounded_rectangle((left + 5, 35, left + 240, 295), radius=25, fill='#368564')
            draw.rectangle((left + 241, 112, left + 243, 145), fill=tab)
            draw.rectangle((left + 244, 112, left + 248, 145), fill='white')
        image.save(original)

        self.cli('--copy', original)
        output = self.root / 'pale-tabs-clean.png'
        self.geometry(output, 2)
        with Image.open(output) as result:
            self.assertFalse(np.all(np.asarray(result) == tab, axis=-1).any())
        self.cli('--copy', output)
        self.assertEqual(output.read_bytes(), (self.root / 'pale-tabs-clean-clean.png').read_bytes())

    def test_dark_gutter_recovery_keeps_ink_inside_each_sticker(self):
        rgba = np.zeros((280, 560, 4), dtype=np.uint8)
        markers = np.zeros(rgba.shape[:2], dtype=np.int32)
        rgba[95:175, 240:320] = (10, 10, 10, 255)
        rgba[95:98, 240:320] = 255
        rgba[172:175, 240:320] = 255
        for index, left in enumerate((40, 320), 1):
            rgba[40:240, left:left + 200] = (45, 135, 100, 255)
            rgba[95:175, left + 50:left + 100] = (17, 17, 17, 255)
            markers[40:240, left:left + 200] = index
        foreground = rgba[..., 3] > 0
        options = [(markers, np.count_nonzero(markers))]

        recovered = split_baked_dark_gutters(rgba, foreground, options, 1)
        np.testing.assert_array_equal(recovered, markers > 0)
        self.assertIsNone(split_baked_dark_gutters(rgba, foreground, options, 2))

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
            self.assertGreater(np.count_nonzero((actual[45, :200, 3] > 0) &
                                                (actual[45, :200, 3] < 255)), 0)
            self.assertFalse(actual[:45, :200, 3].any())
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

    def test_cleanup_and_polish_remove_pale_ridges_without_cutting_the_printed_line(self):
        image = Image.new('RGBA', (420, 250))
        draw = ImageDraw.Draw(image)
        paper = (248, 243, 232, 255)
        draw.rectangle((40, 45, 219, 210), fill=paper)
        draw.line((50, 58, 209, 58), fill='#222222')
        draw.rectangle((82, 91, 170, 102), fill='#292929')
        for left in (57, 90, 123, 156, 189):
            draw.rectangle((left, 38, left + 12, 47), fill='white')
        draw.rectangle((252, 45, 371, 210), fill='#1c85ac')
        for top in (61, 88, 115, 142, 169):
            draw.rectangle((372, top, 375, top + 13), fill='white')
        draw.rectangle((372, 193, 375, 202), fill='#d11550')
        before = np.asarray(image)

        for step in ('cleanup', 'polish'):
            with self.subTest(step=step):
                output, _ = run_stage(image, step)
                result = np.asarray(output)
                self.assertFalse(result[38:53, 60:199, 3].any())
                self.assertFalse(result[58:190, 372:376, 3].any())
                np.testing.assert_array_equal(result[58:211, 50:210], before[58:211, 50:210])
                np.testing.assert_array_equal(result[193:203, 372:376], before[193:203, 372:376])
                self.assertEqual(ndi.label(result[..., 3] > 0)[1], 2)

    def test_rejects_a_border_cut_that_removes_interior_artwork(self):
        sticker = np.ones((100, 130), dtype=bool)
        rim = sticker.copy()
        rim[:5] = False
        self.assertIs(exterior_rim_only(sticker, rim, 24), rim)
        hole = rim.copy()
        hole[12:18, 47:53] = False
        self.assertIs(exterior_rim_only(sticker, hole, 24), sticker)
        gash = rim.copy()
        gash[:55, 47:53] = False
        self.assertIs(exterior_rim_only(sticker, gash, 24), sticker)

    def test_strip_uses_measured_white_on_sharp_and_rounded_pale_stickers(self):
        art = Image.new('RGBA', (440, 240))
        draw = ImageDraw.Draw(art)
        draw.polygon([(36, 70), (61, 70), (77, 35), (101, 66), (128, 37), (149, 68),
                      (172, 52), (182, 83), (205, 88), (189, 115), (205, 144),
                      (183, 149), (169, 182), (145, 169), (122, 198), (96, 172),
                      (73, 186), (59, 153), (35, 152), (52, 125), (29, 110), (48, 92)],
                     fill=(249, 248, 247, 255))
        draw.rounded_rectangle((246, 40, 412, 196), 25, fill=(252, 253, 252, 255))
        draw.rectangle((67, 104, 174, 110), fill='#242424')
        draw.rectangle((264, 104, 373, 110), fill='#242424')
        draw.rectangle((76, 124, 169, 129), fill='white')
        draw.rectangle((266, 125, 377, 130), fill='white')
        expected = np.asarray(art)
        artwork = expected[..., 3] > 0
        rim = ~artwork & (ndi.distance_transform_edt(~artwork) <= 5)
        input_rgba = expected.copy()
        input_rgba[rim] = (254, 254, 254, 255)

        stripped, report = run_stage(Image.fromarray(input_rgba), 'strip')
        np.testing.assert_array_equal(np.asarray(stripped), expected)
        self.assertEqual(len(report['removed_white_borders']), 2)
        self.assertEqual(sum(item['sampled_white_rim_pixels']
                             for item in report['removed_white_borders']), int(rim.sum()))

    def test_samples_an_ivory_band_on_a_sheet_with_the_background_already_removed(self):
        image = Image.new('RGBA', (400, 270))
        draw = ImageDraw.Draw(image)
        draw.rectangle((36, 40, 355, 232), fill='white')
        draw.rectangle((40, 44, 351, 228), fill=IVORY)
        draw.rectangle((49, 53, 342, 219), fill='#222222')
        draw.rectangle((66, 68, 227, 192), fill=IVORY)
        draw.rectangle((267, 53, 342, 219), fill='#d91763')
        rgba = np.array(image)
        mask = rgba[..., 3] > 0

        removed, report = strip_owner_rims(rgba, mask.astype(np.int32), 24, ivory_only=True)
        expected = mask.copy()
        expected[53:220, 49:343] = False
        np.testing.assert_array_equal(removed, expected)
        self.assertEqual(report[0]['sampled_ivory_rim_pixels'], int(expected.sum()))

    def test_polish_removes_repeated_gray_paper_ridges_and_keeps_printed_tape(self):
        image = Image.new('RGBA', (355, 220))
        draw = ImageDraw.Draw(image)
        draw.rectangle((25, 50, 326, 196), fill=(247, 245, 243, 255))
        for left in (42, 82, 122, 162, 202, 242, 282):
            draw.rectangle((left, 39, left + 13, 52), fill=(206, 205, 207, 255))
        draw.rectangle((280, 35, 307, 58), fill='#1462a4')
        draw.rectangle((53, 72, 287, 91), fill='#242424')
        source = np.asarray(image)

        output, _ = run_stage(image, 'polish')
        polished = np.asarray(output)
        self.assertFalse(polished[:50, :280, 3].any())
        self.assertFalse(polished[:50, 308:, 3].any())
        np.testing.assert_array_equal(polished[35:59, 280:308], source[35:59, 280:308])

    def test_strip_keeps_a_bare_notebook_and_the_bare_side_of_a_bordered_sticker(self):
        image = Image.new('RGBA', (430, 245))
        draw = ImageDraw.Draw(image)
        paper = (247, 244, 239, 255)
        ink = '#252525'
        draw.rectangle((28, 35, 192, 202), fill=paper)
        draw.rectangle((28, 35, 192, 202), outline=ink)
        for y in range(59, 202, 21):
            draw.line((29, y, 191, y), fill='#93bad3')
        draw.rectangle((219, 35, 400, 209), fill='white')
        draw.rectangle((224, 35, 395, 204), fill=paper)
        draw.line((224, 35, 395, 35), fill=ink)
        draw.rectangle((340, 36, 395, 204), fill='#ca1756')
        before = np.asarray(image)

        output, report = run_stage(image, 'strip')
        actual = np.asarray(output)
        np.testing.assert_array_equal(actual[:, :210], before[:, :210])
        np.testing.assert_array_equal(actual[35:45, 224:396], before[35:45, 224:396])
        self.assertIn(1, report['stickers_without_verified_rim'])

    def test_background_keeps_thin_notebook_ink_on_a_pale_checkerboard(self):
        y, x = np.ogrid[:310, :420]
        gray = np.where((x // 14 + y // 14) % 2, 237, 253).astype(np.uint8)
        image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
        draw = ImageDraw.Draw(image)
        draw.polygon([(68, 62), (347, 51), (357, 249), (78, 260)], fill=(249, 246, 242))
        outline = [(65, 59), (350, 48), (360, 252), (75, 263), (65, 59)]
        draw.line(outline, fill=(32, 31, 30), width=1)
        for row in range(85, 245, 18):
            draw.line((80, row, 337, row - 10), fill='#9dbcd0')
        source = np.asarray(image)
        ink = np.all(source == (32, 31, 30), axis=2)

        background, _ = run_stage(image, 'background')
        stripped, _ = run_stage(background, 'strip')
        cleaned, _ = run_stage(stripped, 'cleanup')
        for result in (background, stripped, cleaned):
            rgba = np.asarray(result)
            np.testing.assert_array_equal(rgba[ink, :3], source[ink])
            self.assertTrue(np.all(rgba[ink, 3] == 255))
            self.assertEqual(rgba[20, 20, 3], 0)

    def test_source_outline_repairs_checker_teeth_and_missing_paper_on_a_straight_edge(self):
        rgb = np.full((220, 400, 3), 247, dtype=np.uint8)
        rgb[54, 43:357] = (175, 175, 174)
        rgb[71:179, 50:350] = (246, 235, 218)
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[58:185, 43:357] = True
        mask[58:65, 163:178] = False
        for left in range(56, 338, 34):
            mask[45:65, left:left + 10] = True

        repaired = recover_straight_checkerboard_edges(rgb, mask)
        self.assertFalse(repaired[:53, 46:354].any())
        self.assertTrue(repaired[54:185, 46:354].all())

    def test_source_outline_removes_a_joined_checker_strip_over_the_pale_half(self):
        rgb = np.full((220, 400, 3), 247, dtype=np.uint8)
        rgb[65:180, 43:357] = (249, 246, 241)
        rgb[65:180, 232:357] = (8, 81, 180)
        rgb[65, 43:232] = (222, 221, 220)
        artwork = np.zeros(rgb.shape[:2], dtype=bool)
        artwork[65:180, 43:357] = True
        mask = artwork.copy()
        mask[53:65, 43:232] = True

        repaired = recover_straight_checkerboard_edges(rgb, mask)
        self.assertFalse(repaired[:64].any())
        self.assertTrue(repaired[artwork].all())

    def test_curved_outline_trims_pale_tabs_and_keeps_the_colored_edge(self):
        outline = Image.new('L', (310, 270))
        ImageDraw.Draw(outline).ellipse((53, 35, 246, 228), fill=255)
        artwork = np.asarray(outline) > 0
        rgb = np.full((*artwork.shape, 3), 249, dtype=np.uint8)
        rgb[artwork] = (247, 243, 237)
        boundary = artwork & ~ndi.binary_erosion(artwork, iterations=2)
        rgb[boundary] = (225, 224, 223)
        right = artwork & (np.arange(310) >= 156)
        rgb[right] = (4, 74, 165)
        mask = artwork.copy()
        mask[27:43, 132:152] = True
        mask[100:116, 47:64] = True

        repaired = recover_curved_checkerboard_edges(rgb, mask)
        self.assertTrue(repaired[artwork].all())
        self.assertFalse(repaired[27:32, 132:152].any())
        self.assertFalse(repaired[100:116, 47:50].any())

    def test_internal_black_rule_does_not_define_a_rim_on_a_baked_sheet(self):
        rgba = np.zeros((130, 170, 4), dtype=np.uint8)
        artwork = np.zeros(rgba.shape[:2], dtype=bool)
        artwork[15:115, 20:150] = True
        rgba[artwork] = (249, 248, 244, 255)
        rgba[15:115, 20:31] = (254, 254, 254, 255)
        rgba[45:80, 31:35] = (21, 21, 21, 255)
        rgba[88:115, 20:150] = (10, 120, 185, 255)

        removed, _ = strip_owner_rims(rgba, artwork.astype(np.int32), 24, ivory_only=True)
        self.assertFalse(removed.any())

    def test_automatic_separation_does_not_cut_an_unverified_cream_neck(self):
        sheet = Image.new('RGBA', (560, 320))
        draw = ImageDraw.Draw(sheet)
        draw.rectangle((65, 55, 249, 253), fill='#bd1253')
        draw.rectangle((254, 55, 441, 253), fill='#1d5e9d')
        draw.rectangle((250, 136, 253, 166), fill=(250, 246, 239, 255))
        rgba = np.asarray(sheet)

        core, details, _ = find_silhouettes(rgba)
        self.assertEqual(details['sticker_count'], 1)
        self.assertEqual(details['separation_seam_pixels'], 0)
        np.testing.assert_array_equal(core, rgba[..., 3] > 0)

    def test_low_alpha_shadow_between_cream_rims_is_a_rim_only_join(self):
        sheet = Image.new('RGBA', (560, 320))
        draw = ImageDraw.Draw(sheet)
        for x, color in ((57, '#a21847'), (247, '#075e82')):
            draw.rounded_rectangle((x, 60, x + 187, 260), radius=18, fill=(252, 244, 219, 253))
            draw.rounded_rectangle((x + 9, 69, x + 178, 251), radius=9, fill=color)
        draw.rectangle((245, 143, 246, 166), fill=(160, 147, 132, 158))
        rgba = np.asarray(sheet)

        result, info, _ = find_silhouettes(rgba)
        self.assertEqual(info['sticker_count'], 2)
        self.assertGreater(info['separation_seam_pixels'], 0)
        self.assertEqual(info['separation_rim_only_pixels'], info['separation_seam_pixels'])
        self.assertEqual(info['separation_artwork_pixels'], 0)
        self.assertTrue(result[rgba[..., 3] >= 224].all())

    def test_partial_rim_does_not_follow_colored_letter_strokes(self):
        rgb = np.full((140, 210, 3), (250, 246, 239), dtype=np.uint8)
        mask = np.ones(rgb.shape[:2], dtype=bool)
        for x in (12, 18, 24):
            rgb[44:85, x:x + 4] = (0, 93, 170)
        rgb[98:, :] = (0, 93, 170)

        self.assertIs(strip_partial_pale_rim(rgb, mask, 24), mask)

    def test_neutral_rim_follows_tinted_paper_at_different_widths(self):
        rgb = np.full((200, 300, 3), 245, dtype=np.uint8)
        artwork = np.zeros(rgb.shape[:2], dtype=bool)
        artwork[15:196, 4:288] = True
        rgb[artwork] = (248, 235, 219)
        rgb[15:196, 247:288] = (10, 120, 185)
        rgb[75:87, 10:135] = (15, 15, 15)

        stripped = strip_neutral_rim_from_tinted_paper(rgb, np.ones_like(artwork), 24)
        np.testing.assert_array_equal(stripped, artwork)

    def test_uniform_alpha_rim_uses_one_depth_for_white_and_colored_artwork(self):
        rgba = np.zeros((142, 234, 4), dtype=np.uint8)
        sticker = np.zeros(rgba.shape[:2], dtype=bool)
        sticker[10:132, 10:224] = True
        artwork = np.zeros_like(sticker)
        artwork[19:123, 19:215] = True
        rgba[sticker] = (253, 253, 253, 253)
        rgba[artwork] = (248, 242, 233, 253)
        rgba[19:123, 19:81] = (11, 90, 174, 253)
        rgba[19:123, 156:215] = (170, 12, 49, 253)

        stripped = strip_uniform_alpha_rim(rgba, sticker, 24)
        np.testing.assert_array_equal(stripped, artwork)

        # On a bare section the paper shade meets the alpha contour.
        rgba[10:19, 79:110] = (248, 242, 233, 253)
        self.assertIs(strip_uniform_alpha_rim(rgba, sticker, 24), sticker)

    def test_uniform_alpha_rim_follows_the_shade_change_around_an_ivory_oval(self):
        outline = Image.new('L', (320, 240))
        ImageDraw.Draw(outline).ellipse((20, 20, 300, 220), fill=255)
        sticker = np.asarray(outline) > 0
        depth = ndi.distance_transform_edt(sticker)
        artwork = depth >= 9
        rgba = np.zeros((*sticker.shape, 4), dtype=np.uint8)
        rgba[sticker] = (253, 253, 253, 253)
        rgba[artwork] = (250, 246, 240, 253)
        rgba[artwork & (np.arange(240)[:, None] > 188)] = (205, 49, 7, 253)

        stripped = strip_uniform_alpha_rim(rgba, sticker, 24)
        np.testing.assert_array_equal(stripped, artwork)

        shaded_band = np.flatnonzero((depth >= 7) & (depth < 8))
        rgba.reshape(-1, 4)[shaded_band[:round(.15 * len(shaded_band))]] = (245, 245, 245, 253)
        np.testing.assert_array_equal(strip_uniform_alpha_rim(rgba, sticker, 24), artwork)

        # A small printed tip can project into a measurable rim.
        accent = np.zeros_like(sticker)
        accent[25:33, 158:161] = True
        rgba[accent] = (19, 83, 64, 253)
        np.testing.assert_array_equal(strip_uniform_alpha_rim(rgba, sticker, 24), artwork | accent)

        # A wide unbordered arc must veto the continuous-rim estimate.
        bare_arc = sticker & (np.arange(240)[:, None] < 65) & (np.arange(320) < 160)
        rgba[bare_arc] = (250, 246, 240, 253)
        self.assertIs(strip_uniform_alpha_rim(rgba, sticker, 24), sticker)

    def test_cleanup_does_not_split_a_bordered_light_panel_between_ink_clusters(self):
        rgba = np.zeros((540, 945, 4), dtype=np.uint8)
        rgba[..., 3] = 3
        regions = [(24, 28, 250, 204), (274, 23, 502, 207), (526, 27, 756, 203),
                   (28, 230, 252, 408), (276, 238, 505, 414), (360, 431, 840, 519)]
        for x0, y0, x1, y1 in regions:
            rgba[y0:y1, x0:x1] = (253, 253, 253, 253)
            rgba[y0 + 8:y1 - 8, x0 + 8:x1 - 8] = (248, 243, 236, 253)
            rgba[y0 + 8:y1 - 8, x0 + 8:x0 + 80] = (18, 83, 180, 253)
            rgba[y0 + 8:y1 - 8, x1 - 80:x1 - 8] = (184, 13, 62, 253)
        # Ink clusters at each end of the banner leave the middle light,
        # even though the border and the pale panel are continuous.
        rgba[446:493, 485:516] = (17, 17, 17, 253)
        rgba[446:493, 711:757] = (17, 17, 17, 253)

        cleaned, report = execute_pipeline(Image.fromarray(rgba), ['all'], 5, 5, 24, None, lambda _: None)
        details = report['stages'][-1]['details']
        self.assertEqual(details['separated_components'], len(regions))
        self.assertEqual(details['separation_seam_pixels'], 0)
        self.assertTrue(details['retained_artwork_rgba_preserved'])
        self.assertTrue(np.any(np.asarray(cleaned)[..., 3] == 0))
        rerun, second_report = execute_pipeline(cleaned, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertTrue(second_report['unchanged'])
        np.testing.assert_array_equal(np.asarray(rerun), np.asarray(cleaned))

    def test_partial_rim_leaves_the_ink_on_the_bare_top(self):
        image = Image.new('RGBA', (370, 250))
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 39, 337, 220), fill=(247, 240, 235, 255))
        draw.rectangle((38, 39, 329, 212), fill='#c71452')
        draw.rectangle((38, 39, 190, 184), fill='#eee9dc')
        draw.line((38, 39, 190, 39), fill='#222222')
        draw.line((38, 39, 38, 184), fill='#222222')
        draw.rectangle((59, 60, 142, 82), fill='#252525')
        rgba = np.asarray(image)
        mask = rgba[..., 3] > 0
        removed = mask & ~strip_partial_pale_rim(rgba[..., :3], mask, 24)
        self.assertGreater(removed.sum(), 1000)
        self.assertFalse(removed[39:213, 38:330].any())
        self.assertTrue(removed[213:221, 75:295].all())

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

    def test_full_cleanup_warns_about_multiple_pale_joins_without_verbose(self):
        source = self.root / 'multiple-pale-joins.png'
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        for y, positions in ((45, (45, 223, 465, 643)), (270, (45, 250, 465, 670))):
            for x in positions:
                draw.rounded_rectangle((x, y, x + 175, y + 165), radius=12, fill='white')
                draw.rounded_rectangle((x + 5, y + 5, x + 170, y + 160), radius=7, fill='#206772')
                draw.rectangle((x + 11, y + 5, x + 90, y + 125), fill='#f8f5ef')
        for x in (220, 640):
            draw.rectangle((x, 110, x + 3, 141), fill=(255, 255, 255, 160))
        image.save(source)

        result = self.cli('--copy', '--debug', source)
        warning = 'separated several joined stickers using pale edges'
        self.assertIn(warning, result.stderr)
        output = source.with_name('multiple-pale-joins-clean.png')
        self.geometry(output, 8, border=4)
        report = json.loads(source.with_name('multiple-pale-joins-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertTrue(details['retained_artwork_rgba_preserved'])
        repeated = self.cli(output)
        self.assertIn('unchanged', repeated.stdout)
        self.assertIn(warning, repeated.stderr)

        blocked = source.with_name('multiple-uncertain-joins.png')
        for x in (220, 640):
            draw.rectangle((x, 110, x + 3, 141), fill='#5a5a5a')
        image.save(blocked)
        result = self.cli('--copy', '--debug', blocked)
        self.assertIn('Some stickers may still be joined (8 apparent designs in 6 connected shapes)', result.stderr)
        report = json.loads(blocked.with_name('multiple-uncertain-joins-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertEqual(details['separation_seam_pixels'], 0)

    def test_cream_sticker_join_moves_only_one_sticker(self):
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        blue, cream = '#206772', '#f8f5ef'
        for y in (45, 270):
            for x in (45, 223 if y == 45 else 234, 445, 667):
                draw.rounded_rectangle((x, y, x + 175, y + 165), radius=12, fill='white')
                draw.rounded_rectangle((x + 5, y + 5, x + 170, y + 160), radius=7, fill=blue)
                if y == 45 and x in (45, 223):
                    draw.rectangle((x + 10, y + 10, x + 165, y + 140), fill=cream)
        draw.rectangle((220, 103, 223, 141), fill='white')

        result, report = execute_pipeline(image, ['all'], 5, 5, 24, None, lambda _: None)
        details = report['stages'][-1]['details']
        self.assertEqual(result.size, image.size)
        self.assertEqual(details['separated_components'], 8)
        self.assertGreater(details['separation_seam_pixels'], 0)
        self.assertEqual(details['separation_rim_only_pixels'], details['separation_seam_pixels'])
        moves = [p for p in details['placements'] if list(p['artwork_origin']) != p['source_box'][:2]]
        self.assertEqual(len(moves), 1)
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
