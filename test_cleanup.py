"""Integration tests for the on-disk sticker-sheet CLI."""
from contextlib import redirect_stdout
import io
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

from artwork_masks import ArtworkMasks, remove_export_haze
from border_polish import antialiased_coverage, new_rim_pinholes, rim_surface_defects
from regression import measure
from sheet_cleanup import (arrange, cleanup_review, cleanup_stamp, execute_pipeline, number_sticker_boxes,
                           nudge_touching_sticker, print_numbered_layout, run_planned_cleanup,
                           run_stage, verify_stripped_artwork)
from silhouette import (detached_contour_fringe, exterior_rim_only, find_silhouettes, grid_markers, perimeter_artwork, recover_curved_checkerboard_edges,
                        recover_straight_checkerboard_edges, remove_checkerboard_projections,
                        preserve_opaque_split_artwork, separate_light_matte,
                        separation_details, shared_white_rims, split_baked_dark_gutters, split_pale_joins,
                        split_translucent_rim_join,
                        strip_neutral_rim_from_tinted_paper, strip_patchy_panel_rim, strip_uneven_white_rim,
                        strip_owner_rims, strip_partial_pale_rim, strip_rim_from_cream_panel, strip_uniform_alpha_rim,
                        stripped_rim_residue, trim_joined_rim_residue, unverified_deep_cut)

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

    def test_export_haze_breaks_faint_join_without_losing_soft_artwork(self):
        rgba = np.zeros((100, 170, 4), dtype=np.uint8)
        rgba[20:80, 20:66] = (75, 28, 185, 255)
        rgba[20:80, 80:145] = (205, 34, 12, 255)
        rgba[20:80, 19] = (75, 28, 185, 9)
        rgba[18:20, 22:65] = (75, 28, 185, 112)
        rgba[50, 66:80] = (241, 12, 70, 1)
        rgba[4, 20:42] = (255, 255, 255, 8)
        rgba[88:94, 38:47] = (244, 159, 71, 255)
        before = rgba.copy()
        self.assertGreater(remove_export_haze(rgba, 2), 0)
        self.assertEqual(rgba[50, 71, 3], 0)
        self.assertFalse(rgba[4].any())
        np.testing.assert_array_equal(rgba[20:80, 19], before[20:80, 19])
        np.testing.assert_array_equal(rgba[18:20], before[18:20])
        np.testing.assert_array_equal(rgba[88:94], before[88:94])

    def test_dark_backing_is_restored_from_the_opaque_source(self):
        rgb = np.full((102, 245, 3), (244, 240, 222), dtype=np.uint8)
        foreground = np.zeros(rgb.shape[:2], dtype=bool)
        foreground[12:90, 15:100] = True
        foreground[12:90, 110:220] = True
        rgb[foreground] = (12, 17, 22)
        rgb[27:63, 24:83] = (240, 223, 188)
        rgb[16:86, 114:215] = (34, 111, 174)
        owners = np.zeros_like(foreground, dtype=np.int32)
        owners[27:63, 24:83] = 1
        owners[12:90, 110:220] = 2
        fixed, restored = preserve_opaque_split_artwork(rgb, foreground, owners)
        self.assertEqual(restored, np.count_nonzero(foreground & (owners == 0)))
        np.testing.assert_array_equal(fixed > 0, foreground)
        self.assertTrue((fixed[12:90, 15:100] == 1).all())

    def test_light_matte_recovers_independent_dark_and_colored_silhouettes(self):
        rgba = np.full((120, 230, 4), (253, 252, 252, 255), dtype=np.uint8)
        rgba[25:95, 20:105] = (18, 19, 21, 255)
        rgba[25:95, 111:210] = (221, 67, 128, 255)
        rgba[42:82, 39:87] = (248, 236, 214, 255)
        reference = np.zeros(rgba.shape[:2], dtype=bool)
        reference[25:95, 20:210] = True
        candidate, count, loss = separate_light_matte(rgba, reference, expected=2)
        self.assertEqual((count, loss), (2, 0))
        self.assertTrue(candidate[42:82, 39:87].all())
        self.assertFalse(candidate[:, 106:110].any())

    def test_layout_nudges_multiple_independent_joins(self):
        tile = np.full((30, 28, 4), 255, dtype=np.uint8)
        items = [{'tile': tile} for _ in range(4)]
        positions = [(14, 14), (43, 14), (14, 70), (43, 70)]
        adjusted = nudge_touching_sticker(items, positions, 120, 120, 5, 8)
        self.assertIsNotNone(adjusted)
        self.assertEqual(sum(before != after for before, after in zip(positions, adjusted)), 2)
        labels = np.zeros((120, 120), dtype=np.int32)
        for number, (x, y) in enumerate(adjusted, 1):
            labels[y:y + 30, x:x + 28] = number
        self.assertEqual(ndi.label(labels > 0, np.ones((3, 3)))[1], 4)

    def test_artwork_checks_distinguish_modified_ink_and_exterior_pixels(self):
        artwork = np.zeros((95, 150, 4), dtype=np.uint8)
        artwork[20:73, 20:123] = (13, 21, 23, 255)
        owners = ArtworkMasks.from_alpha(artwork)
        result = artwork.copy()
        result[22, 23] = (255, 255, 255, 255)
        result[5, 13] = (255, 255, 255, 1)
        details = owners.inspect_rims(artwork, result, 5, gap=3)
        self.assertEqual(details['changed_artwork_pixels'], 1)
        self.assertEqual(details['unowned_exterior_pixels'], 1)

    def test_debug_checkpoints_resume_from_completed_artwork_without_restripping(self):
        original = self.root / 'resume.png'
        self.draw_sheet(original)
        source = Image.open(original).convert('RGBA')
        directory = self.root / 'checkpoints'
        calls = []

        def interrupt(image, step, *args, **kwargs):
            if step == 'layout':
                raise ValueError('test interruption during layout')
            return run_stage(image, step, *args, **kwargs)

        with patch('sheet_cleanup.run_stage', side_effect=interrupt):
            with self.assertRaisesRegex(ValueError, 'test interruption'):
                execute_pipeline(source, ['all'], 4, 3, 24, None, lambda _: None,
                                 expects=3, checkpoint_dir=directory)

        def track(image, step, *args, **kwargs):
            calls.append(step)
            return run_stage(image, step, *args, **kwargs)

        with patch('sheet_cleanup.run_stage', side_effect=track):
            resumed, report = execute_pipeline(source, ['all'], 4, 3, 24, None, lambda _: None,
                                               expects=3, checkpoint_dir=directory)
        expected, _ = execute_pipeline(source, ['all'], 4, 3, 24, None, lambda _: None, expects=3)
        self.assertEqual(calls, ['layout', 'add-rims'])
        np.testing.assert_array_equal(resumed, expected)
        folder = Path(report['checkpoint_directory'])
        self.assertTrue((folder / '02-strip-rims-owners.npy').is_file())
        self.assertTrue((folder / '04-add-rims-changes.png').is_file())
        self.assertFalse((folder / 'last-failure.json').exists())
        final = report['stages'][-1]['details']
        self.assertEqual(final['changed_artwork_pixels'], 0)
        self.assertEqual(final['unowned_exterior_pixels'], 0)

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

    def test_checkerboard_sheet_keeps_wide_printed_banner_in_one_piece(self):
        name = 'meats agreeable 7 3.png'
        source = self.root / name
        source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
        self.cli('--copy', '--debug', source)
        output = source.with_stem(source.stem + '-clean')
        self.geometry(output, 7, border=4)
        self.assertGreaterEqual(measure(output, 7)['gap'], 5)
        report = json.loads(source.with_stem(source.stem + '-report').with_suffix('.json').read_text())
        background, strip, layout, finish = (stage['details'] for stage in report['stages'])
        self.assertEqual(background['background'], 'pale_checkerboard')
        self.assertEqual(background['sticker_count'], 7)
        self.assertFalse(strip['separation_seam_pixels'])
        banners = [entry for entry in layout['placements']
                   if entry['source_box'][2] - entry['source_box'][0] > 1000]
        self.assertEqual(len(banners), 1)
        self.assertTrue(finish['retained_artwork_rgba_preserved'])

    def test_mixed_white_and_cream_rims_clear_to_the_print(self):
        fixtures = CLI.parent / 'regression-inputs'
        cases = (
            ('meats agreeable 7 2-orig.png', ((480, 495), (500, 493)),
             ((480, 485), (485, 454), (540, 300))),
            ('meats agreeable 7 5-orig.png', ((660, 391), (900, 393)),
             ((660, 383), (1149, 193), (950, 200))),
        )
        for name, collar, artwork in cases:
            with self.subTest(name=name):
                with Image.open(fixtures / name) as original:
                    transparent, _ = run_stage(original, 'make-transparent')
                    bare, details = run_stage(transparent, 'strip-rims', expects=7)
                self.assertEqual(details['sticker_count'], 7)
                for point in collar:
                    self.assertEqual(transparent.getpixel(point)[3], 255, point)
                    self.assertEqual(bare.getpixel(point), (0, 0, 0, 0), point)
                for point in artwork:
                    self.assertEqual(bare.getpixel(point), transparent.getpixel(point), point)
                    self.assertEqual(bare.getpixel(point)[3], 255, point)
                laid_out, _ = run_stage(bare, 'layout', expects=7)
                rimmed, _ = run_stage(laid_out, 'add-rims', expects=7, artwork_verified=True)
                output = self.root / name
                rimmed.save(output)
                self.geometry(output, 7, border=4)

    def test_checkerboard_preserves_neutral_paper_at_sticker_edges(self):
        fixture = CLI.parent / 'regression-inputs' / 'meats blessed are 8 4-orig.png'
        with Image.open(fixture) as original:
            transparent, background = run_stage(original, 'make-transparent')
            bare, details = run_stage(transparent, 'strip-rims', expects=8)
            rgba = original.convert('RGBA')
        self.assertEqual(background['background'], 'pale_checkerboard')
        self.assertEqual(details['sticker_count'], 8)
        for point in ((50, 180), (92, 70), (412, 560), (831, 650), (1255, 400)):
            self.assertEqual(bare.getpixel(point), rgba.getpixel(point), point)
        for point in ((40, 180), (400, 560), (822, 650), (1240, 400)):
            self.assertEqual(bare.getpixel(point), (0, 0, 0, 0), point)
        laid_out, _ = run_stage(bare, 'layout', expects=8)
        rimmed, _ = run_stage(laid_out, 'add-rims', expects=8, artwork_verified=True)
        output = self.root / 'blessed-clean.png'
        rimmed.save(output)
        self.geometry(output, 8, border=4)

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
            check_background(rgba, 'layout bare artwork' if kwargs.get('artwork_only') else 'render new rims')
            return arrange(rgba, *args, **kwargs)

        with patch('silhouette.strip_owner_rims', side_effect=strip), patch('sheet_cleanup.arrange', side_effect=render):
            result, _ = execute_pipeline(image, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertEqual(checkpoints, ['strip old rims', 'layout bare artwork', 'render new rims'])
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

        with self.assertRaisesRegex(ValueError, 'Run --strip-background first'):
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

    def test_full_cleanup_rechecks_pixels_without_writing_a_completion_stamp(self):
        source = self.root / 'repeat.png'
        self.draw_sheet(source)
        self.cli(source)
        saved = source.read_bytes()
        repeated = self.cli('--verbose', source).stdout
        self.assertIn('Starting all', repeated)
        self.assertIn('nothing left to clean', repeated)
        self.assertEqual(source.read_bytes(), saved)

        with Image.open(source) as result:
            self.assertNotIn('stixcut-cleanup', result.info)
            edited = result.copy()
            edited.putpixel((0, 0), (1, 0, 0, 0))
            _, changed = execute_pipeline(edited, ['all'], 5, 5, 24, None, lambda _: None)
            _, resized_rim = execute_pipeline(result, ['all'], 6, 5, 24, None, lambda _: None)
        for report in (changed, resized_rim):
            self.assertEqual([stage['stage'] for stage in report['stages']],
                             ['make-transparent', 'strip-rims', 'layout', 'add-rims'])

    def test_full_cleanup_rechecks_an_older_stamp_with_a_border_tab(self):
        image = Image.new('RGBA', (476, 272))
        ImageDraw.Draw(image).rounded_rectangle((53, 39, 354, 225), radius=22, fill='#25448f')
        clean, _ = execute_pipeline(image, ['all'], 5, 5, 24, None, lambda _: None)
        previous = clean.copy()
        _, top, _, _ = clean.getchannel('A').getbbox()
        draw = ImageDraw.Draw(previous)
        draw.rectangle((140, top - 8, 152, top), fill='white')
        draw.line((143, top - 5, 147, top - 5), fill=(222, 225, 223, 243))
        previous.info['stixcut-cleanup'] = cleanup_stamp(previous, 5, 5, 24, None, None, version=4)

        repaired, _ = execute_pipeline(previous, ['all'], 5, 5, 24, None, lambda _: None)
        np.testing.assert_array_equal(np.asarray(repaired), np.asarray(clean))
        _, repeated = execute_pipeline(repaired, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertTrue(repeated['unchanged'])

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

    def test_revert_multiple_backups_uses_newest_first(self):
        source = self.root / 'sheet.png'
        Image.new('RGBA', (2, 2), 'green').save(source)
        current = source.read_bytes()
        original_dir = source.parent / '.originals'
        original_dir.mkdir()
        oldest, earlier, latest = [original_dir / name for name in (
            'sheet-orig.png', 'sheet-orig.2.png', 'sheet-orig.10.png')]
        for path, color in zip((oldest, earlier, latest), ('blue', 'pink', 'gold')):
            Image.new('RGBA', (2, 2), color).save(path)
        restored = earlier.read_bytes()

        plan = self.cli('--revert', 2, '--plan', source)
        self.assertEqual(self.cli('revert', 2, '--plan', source).stdout, plan.stdout)
        self.assertIn(f'restore {earlier.resolve()}', plan.stdout)
        self.assertIn('--revert 2 ', plan.stdout)
        self.assertIn(latest.name, plan.stdout)
        self.assertEqual(source.read_bytes(), current)
        self.assertEqual(set(original_dir.iterdir()), {oldest, earlier, latest})
        for count in (0, -1, 4, '1.5'):
            result = self.cli('--revert', count, source, ok=False)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertEqual(source.read_bytes(), current)
            self.assertEqual(set(original_dir.iterdir()), {oldest, earlier, latest})

        self.cli('revert', 2, source)
        self.assertEqual(source.read_bytes(), restored)
        self.assertEqual(set(original_dir.iterdir()), {oldest})
        self.cli('--revert', source)
        self.assertEqual(list(original_dir.iterdir()), [])

    def test_plan_explains_order_and_prints_runnable_commands(self):
        source = self.root / "a friend's sheet.png"
        self.draw_sheet(source)
        original = source.read_bytes()
        preview = self.cli('--plan', source).stdout
        self.assertEqual(self.cli('plan', source).stdout, preview)
        self.assertEqual(self.cli(source, 'plan').stdout, preview)
        flags = ('--make-transparent', '--strip-rims', '--layout', '--add-rims')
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
        self.assertEqual(self.cli('plan').stdout, reference)
        self.assertIn('sheet.png', reference)
        self.assertIn('--add-rims', reference)
        self.assertIn('Sticker layout', preview)

    def test_four_stage_workflow_reserves_the_finished_rim_gap(self):
        bare = Image.new('RGBA', (360, 253))
        draw = ImageDraw.Draw(bare)
        draw.rounded_rectangle((22, 30, 165, 214), radius=20, fill='#112c75')
        draw.rounded_rectangle((180, 36, 335, 209), radius=20, fill='#9a2c41')
        artwork = np.asarray(bare)
        mask = artwork[..., 3] > 0
        sheet = artwork.copy()
        sheet[ndi.binary_dilation(mask, iterations=5) & ~mask] = 255
        path = self.root / 'stages.png'
        Image.fromarray(sheet).save(path)
        self.assertIn('unchanged', self.cli('--make-transparent', path).stdout)
        self.cli('--strip-rims', '--expects', 2, path)
        with Image.open(path) as stripped:
            np.testing.assert_array_equal(np.asarray(stripped), artwork)
        flags = ('--border', 6, '--gap', 8, '--expects', 2)
        self.cli('--layout', *flags, path)
        with Image.open(path) as image:
            laid = np.asarray(image)
            self.assertEqual(image.width * 4, image.height * 7)
        self.assertEqual(np.count_nonzero(laid[..., 3]), int(mask.sum()))
        self.cli('--add-rims', *flags, path)
        with Image.open(path) as image:
            finished = np.asarray(image)
        bare_pixels = laid[..., 3] > 0
        np.testing.assert_array_equal(finished[bare_pixels], laid[bare_pixels])
        self.assertTrue(np.all(finished[~bare_pixels & (finished[..., 3] > 0), :3] == 255))
        self.assertIn('unchanged', self.cli('--add-rims', *flags, path).stdout)

    def test_cut_mask_inputs_are_skipped_in_batches_and_plans(self):
        mask = self.root / 'sheet-cut-mask.png'
        mask.write_bytes(b'cut mask preview')
        sheet = self.root / 'sheet.png'
        self.draw_sheet(sheet)
        result = self.cli('--copy', self.root)
        self.assertIn('INFO sheet-cut-mask.png: skipping cut mask', result.stdout)
        self.assertTrue(sheet.with_stem('sheet-clean').is_file())
        self.assertFalse(mask.with_stem('sheet-cut-mask-clean').exists())
        plan = self.cli('--plan', mask)
        self.assertEqual(plan.stdout, 'INFO sheet-cut-mask.png: skipping cut mask\n')
        self.assertEqual(mask.read_bytes(), b'cut mask preview')

    def test_sticker_limits_strip_polish_and_cleanup_to_the_selected_sticker(self):
        for stage in ('strip-rims', 'polish', 'cleanup'):
            with self.subTest(stage=stage):
                image = Image.new('RGBA', (420, 200))
                draw = ImageDraw.Draw(image)
                for x in (35, 235):
                    if stage != 'cleanup':
                        draw.rectangle((x - 5, 45, x + 153, 152), fill='white')
                    draw.rectangle((x, 50, x + 148, 147), fill='#355682')
                    if stage == 'cleanup':
                        draw.rectangle((x + 15, 47, x + 34, 49), fill=(230, 230, 235, 220))
                        draw.rectangle((x + 45, 40, x + 49, 41), fill='white')
                    if stage == 'polish':
                        for xx in range(x + 17, x + 128, 4):
                            draw.line((xx, 42, xx, 46), fill='white')
                        draw.point((x + 55, 47), fill=(0, 0, 0, 0))
                source = self.root / f'{stage}.png'
                image.save(source)
                flags = ('--' + stage, '--sticker', 2, '--grid', '1x2', '--expects', 2)
                self.assertIn('--sticker 2', self.cli(*flags, '--plan', source).stdout)
                self.cli(*flags, '--copy', source)
                with Image.open(source.with_stem(source.stem + '-clean')) as edited:
                    result = np.asarray(edited)
                original = np.asarray(image)
                np.testing.assert_array_equal(result[:, :210], original[:, :210])
                self.assertFalse(np.array_equal(result[:, 210:], original[:, 210:]))
                np.testing.assert_array_equal(result[55:145, 240:380], original[55:145, 240:380])

    def test_add_rims_accepts_one_numbered_sticker_and_keeps_the_rest_unchanged(self):
        image = Image.new('RGBA', (360, 225))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((25, 35, 135, 155), radius=16, fill='#112c75')
        draw.rounded_rectangle((175, 55, 328, 181), radius=15, fill='#9a2c41')
        source = self.root / 'single-rim.png'
        image.save(source)
        original = source.read_bytes()
        flags = ('--add-rims', '--sticker', 2, '--border', 5, '--gap', 5,
                 '--grid', '1x2', '--expects', 2)
        plan = self.cli(*flags, '--plan', source).stdout
        self.assertIn('--sticker 2 --add-rims', plan)
        self.assertIn('Sticker layout', plan)
        self.assertEqual(source.read_bytes(), original)
        self.assertIn('only 2 separate stickers',
                      self.cli('--add-rims', '--sticker', 3, source, ok=False).stderr)

        self.cli(*flags, source)
        before = np.asarray(image)
        with Image.open(source) as result:
            after = np.asarray(result)
        self.assertEqual(before.shape, after.shape)
        np.testing.assert_array_equal(before[:, :160], after[:, :160])
        visible = before[..., 3] > 0
        np.testing.assert_array_equal(before[visible], after[visible])
        added = ~visible & (after[..., 3] > 0)
        self.assertTrue(added.any())
        self.assertTrue((after[added, :3] == 255).all())
        self.assertIn('unchanged', self.cli(*flags, source).stdout)

    def test_border_width_with_sticker_runs_only_the_border_stage(self):
        image = Image.new('RGBA', (300, 200))
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 40, 110, 160), fill='#112c75')
        draw.rectangle((145, 40, 260, 160), fill='#9a2c41')
        source = self.root / 'selected-border.png'
        image.save(source)
        plan = self.cli('--border=3', '--sticker', 2, '--plan', source)
        self.assertIn('--sticker 2 --border 3', plan.stdout)
        self.cli('--border', 3, '--sticker', 2, '--debug', source)
        report = json.loads(source.with_name('selected-border-report.json').read_text())
        self.assertEqual([stage['stage'] for stage in report['stages']], ['border'])
        self.assertEqual(report['stages'][0]['details']['rimmed_sticker'], 2)
        with Image.open(source) as finished:
            after = np.asarray(finished)
            before = np.asarray(image)
            np.testing.assert_array_equal(after[:, :130], before[:, :130])
            np.testing.assert_array_equal(after[before[..., 3] > 0], before[before[..., 3] > 0])
            self.assertEqual(after[100, 142].tolist(), [255, 255, 255, 255])
            self.assertEqual(after[100, 141].tolist(), [0, 0, 0, 0])

    def test_selected_rim_warns_but_saves_when_it_touches_a_neighbor(self):
        image = Image.new('RGBA', (300, 200))
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 40, 125, 160), fill='#112c75')
        draw.rectangle((130, 40, 260, 160), fill='#9a2c41')
        source = self.root / 'rim-clearance.png'
        image.save(source)
        flags = ('--add-rims', '--sticker', 1, '--border', 5, '--gap', 5, '--expects', 2)
        result = self.cli(*flags, source)
        self.assertIn('New rims on stickers 1 and 2 touch, overlap, or leave less than 5px', result.stderr)
        original = np.asarray(image)
        with Image.open(source) as result:
            finished = np.asarray(result)
        self.assertEqual(finished[100, 128].tolist(), [255, 255, 255, 255])
        np.testing.assert_array_equal(finished[original[..., 3] > 0], original[original[..., 3] > 0])
        self.assertIn('unchanged', self.cli(*flags, source).stdout)

    def test_add_rims_allows_overlap_and_layout_can_run_in_the_same_command(self):
        image = Image.new('RGBA', (300, 200))
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 40, 125, 160), fill='#112c75')
        draw.rectangle((133, 40, 260, 160), fill='#9a2c41')
        source = self.root / 'overlap.png'
        image.save(source)
        original = np.asarray(image)
        result = self.cli('--add-rims', '--expects', 2, '--copy', source)
        self.assertIn('touch, overlap, or leave less than 5px', result.stderr)
        with Image.open(source.with_name('overlap-clean.png')) as result:
            finished = np.asarray(result)
        np.testing.assert_array_equal(finished[original[..., 3] > 0], original[original[..., 3] > 0])
        self.assertTrue(np.all(finished[100, 126:133] == 255))

        selected = self.root / 'layout-one-rim.png'
        image.save(selected)
        self.cli('--layout', '--add-rims', '--sticker', 2, '--expects', 2, '--debug', selected)
        one = json.loads(selected.with_name('layout-one-rim-report.json').read_text())
        self.assertEqual(one['stages'][-1]['details']['rimmed_sticker'], 2)
        with Image.open(selected) as result:
            data = np.asarray(result)
        labels, _ = ndi.label(data[..., 3] > 0)
        self.assertEqual(len(np.unique(labels[np.all(data == 255, axis=2)])), 1)

        both = self.root / 'layout-rim-range.png'
        image.save(both)
        flags = ('--layout', '--add-rims', '--sticker', '1-2', '--debug')
        preview = self.cli(*flags, '--plan', both).stdout
        self.assertIn('Output canvas', preview)
        self.assertIn('--sticker 1-2', preview)
        self.cli(*flags, both)
        report = json.loads(both.with_stem(both.stem + '-report').with_suffix('.json').read_text())
        self.assertEqual(report['stages'][-1]['details']['rimmed_stickers'], [1, 2])

        plan = self.cli('--add-rims', '--layout', '--plan', source)
        self.assertIn('--layout --add-rims', plan.stdout)
        self.cli('--add-rims', '--layout', '--expects', 2, '--debug', source)
        report = json.loads(source.with_name('overlap-report.json').read_text())
        self.assertEqual([item['stage'] for item in report['stages']], ['layout', 'add-rims'])
        self.assertGreaterEqual(measure(source, 2)['gap'], 5)

    def test_radiate_replaces_old_rims_from_the_artwork_edge(self):
        image = Image.new('RGBA', (370, 210))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((34, 45, 144, 155), radius=12, fill='#25448f')
        draw.rounded_rectangle((199, 45, 324, 155), radius=12, fill='#a62349')
        artwork = np.asarray(image)
        print_mask = artwork[..., 3] > 0
        distance = ndi.distance_transform_edt(~print_mask)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= 10)] = 255
        sheet[88:106, 23:31] = 255
        source = self.root / 'radiate.png'
        Image.fromarray(sheet).save(source)

        self.cli('--step', 'border', '--border', 4, '--expects', 2, '--copy', '--debug', source)
        output = source.with_name('radiate-clean.png')
        with Image.open(output) as rendered:
            result = np.asarray(rendered)
        np.testing.assert_array_equal(result[print_mask], artwork[print_mask])
        np.testing.assert_array_equal(result[96, 30:34], np.full((4, 4), 255))
        self.assertEqual(int(result[96, 29, 3]), 0)
        self.assertTrue(np.all(result[88:106, 23:29] == 0))
        rim_limit = ndi.binary_dilation(print_mask, np.ones((3, 3)), iterations=4)
        self.assertFalse(np.any(result[~rim_limit]))
        details = json.loads(source.with_name('radiate-report.json').read_text())['stages'][-1]['details']
        self.assertEqual(details['border_strategy'], 'radiate')
        self.assertGreater(details['cleared_exterior_pixels'], 0)

        output.unlink()
        self.cli('--add-rims', '--sticker', 1, '--border', 4, '--copy', source)
        with Image.open(output) as rendered:
            selected = np.asarray(rendered)
        np.testing.assert_array_equal(selected[:, 180:], sheet[:, 180:])
        np.testing.assert_array_equal(selected[print_mask], artwork[print_mask])
        self.assertEqual(int(selected[96, 29, 3]), 0)

        output.unlink()
        self.cli('--step', 'border', '--border', 4, '--border-strategy', 'extend', '--copy', source)
        with Image.open(output) as rendered:
            extended = np.asarray(rendered)
        np.testing.assert_array_equal(extended[sheet[..., 3] > 0], sheet[sheet[..., 3] > 0])

    def test_strip_rims_clears_a_pale_coating_and_rim_without_cutting_print(self):
        image = Image.new('RGBA', (470, 300))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 42, 183, 235), radius=18, fill=(26, 57, 84, 253))
        draw.rounded_rectangle((219, 52, 409, 228), radius=18, fill=(123, 23, 30, 254))
        draw.ellipse((90, 100, 120, 140), fill=(255, 255, 255, 253))
        artwork = np.asarray(image)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        rim = (distance > 0) & (distance <= 5)
        fringe = (distance > 5) & (distance <= 8)
        source = artwork.copy()
        source[rim] = (253, 254, 252, 254)
        source[fringe] = (237, 236, 236, 155)
        result, details = run_stage(Image.fromarray(source), 'strip-rims')
        np.testing.assert_array_equal(np.asarray(result), artwork)
        self.assertEqual(details['source_opacity_fringe_pixels'], int(fringe.sum()))
        self.assertEqual(details['traced_white_rim_pixels'], int(rim.sum()))

        source_image = Image.fromarray(source)
        stages = ('make-transparent', 'strip-rims', 'layout', 'add-rims')
        manual = source_image
        for stage in stages:
            manual, _ = execute_pipeline(manual, [stage], 5, 5, 24, None, lambda _: None)
        automatic, report = execute_pipeline(source_image, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertEqual([stage['stage'] for stage in report['stages']], list(stages))
        np.testing.assert_array_equal(np.asarray(automatic), np.asarray(manual))
        unchanged, repeat = execute_pipeline(manual, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertTrue(repeat['unchanged'])
        np.testing.assert_array_equal(np.asarray(unchanged), np.asarray(manual))

    def test_layout_plan_previews_the_actual_canvas_and_keeps_the_artwork_arrangement(self):
        image = Image.new('RGBA', (385, 220))
        draw = ImageDraw.Draw(image)
        draw.rectangle((5, 8, 90, 105), fill='#112c75')
        draw.rectangle((120, 10, 280, 62), fill='#9a2c41')
        draw.rectangle((125, 115, 365, 191), fill='#154c3e')
        draw.line((91, 33, 119, 33), fill=(255, 255, 255, 1))
        draw.rectangle((2, 150, 6, 181), fill=(255, 255, 255, 1))
        source = self.root / 'layout-preview.png'
        image.save(source)
        original = source.read_bytes()
        flags = ('--layout', '--add-rims', '--border', 8, '--expects', 3)
        plan = self.cli(*flags, '--plan', source).stdout
        self.assertEqual(source.read_bytes(), original)
        self.cli(*flags, '--debug', source)
        report = json.loads(source.with_name('layout-preview-report.json').read_text())
        layout = report['stages'][0]['details']
        width, height = layout['size']
        self.assertEqual(width * 4, height * 7)
        self.assertIn(f'Output canvas {width} × {height}px', plan)
        bounds = []
        offsets = []
        for item in layout['placements']:
            left, top, right, bottom = item['source_box']
            x, y = map(int, item['artwork_origin'])
            bounds.append((slice(y, y + bottom - top), slice(x, x + right - left)))
            offsets.append((x - left, y - top))
        self.assertEqual(len(bounds), 3)
        self.assertLessEqual(np.ptp(np.array(offsets), axis=0).max(), 5)
        with redirect_stdout(io.StringIO()) as preview:
            print_numbered_layout(number_sticker_boxes(bounds), canvas_size=(width, height))
        self.assertTrue(plan.endswith(preview.getvalue()))

    def test_sampled_rim_width_is_independent_for_each_sticker(self):
        from silhouette import trim_sampled_rim_edges

        image = Image.new('RGBA', (660, 300))
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 40, 188, 247), fill='#092952')
        draw.rectangle((239, 45, 395, 242), fill='#9e193b')
        draw.rectangle((448, 50, 625, 235), fill=(247, 242, 229, 255))
        draw.rectangle((487, 91, 585, 109), fill='#1d3358')
        bare = np.asarray(image)
        sheet = bare.copy()
        for left, right, width in ((30, 188, 4), (239, 395, 7)):
            member = np.zeros(bare.shape[:2], dtype=bool)
            member[:, left:right + 1] = bare[:, left:right + 1, 3] > 0
            distance = ndi.distance_transform_edt(~member)
            sheet[(distance > 0) & (distance <= width)] = 255

        trims = trim_sampled_rim_edges(sheet, 24)
        self.assertEqual([trim['sampled_width_px'] for trim in trims], [4, 7])
        self.assertTrue(all(trim['continuous'] for trim in trims))
        np.testing.assert_array_equal(sheet, bare)

    def test_strip_rims_traces_white_band_across_cream_artwork(self):
        image = Image.new('RGBA', (420, 220))
        draw = ImageDraw.Draw(image)
        draw.ellipse((25, 25, 190, 190), fill='#bd1449')
        draw.rounded_rectangle((225, 30, 395, 186), radius=16, fill='#f0ede5')
        draw.rectangle((250, 72, 365, 90), fill='#12345b')
        artwork = np.array(image)
        yy, xx = np.indices(artwork.shape[:2])
        circle = (xx < 200) & (artwork[..., 3] > 0)
        artwork[circle & (yy >= 73) & (yy < 140)] = (240, 237, 229, 255)
        artwork[circle & (yy >= 140)] = (12, 12, 12, 255)
        distance = ndi.distance_transform_edt(~circle)
        rim = (distance > 0) & (distance <= 5)
        sheet = artwork.copy()
        sheet[rim] = (253, 253, 253, 255)
        sheet[rim & (yy < 110)] = (249, 249, 249, 255)

        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims')

        self.assertEqual([trim['sampled_width_px'] for trim in
                          details['sampled_paper_rim_trims']], [5])
        np.testing.assert_array_equal(np.asarray(stripped), artwork)

    def test_strip_rims_extrapolates_across_an_identical_white_panel(self):
        image = Image.new('RGBA', (500, 270))
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 44, 215, 217), fill='white')
        draw.rectangle((35, 44, 215, 151), fill='#134994')
        draw.rectangle((108, 178, 151, 191), fill='#202020')
        draw.rectangle((276, 40, 455, 216), fill='white')
        draw.rectangle((276, 40, 455, 140), fill='#a82152')
        artwork = np.asarray(image)
        sheet = artwork.copy()
        first_sticker = (artwork[..., 3] > 0) & (np.arange(image.width) < 240)
        distance = ndi.distance_transform_edt(~first_sticker)
        sheet[(distance > 0) & (distance <= 7)] = 255

        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims', expects=2)
        np.testing.assert_array_equal(np.asarray(stripped), artwork)
        trims = details['sampled_paper_rim_trims']
        self.assertEqual([(rim['method'], rim['sampled_width_px']) for rim in trims],
                         [('extrapolate over white', 7)])

    def test_strip_rims_does_not_copy_a_wavy_rim_into_a_white_panel(self):
        image = Image.new('RGBA', (340, 270))
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 45, 292, 211), fill='white')
        draw.rectangle((40, 45, 292, 151), fill='#134994')
        draw.rectangle((108, 178, 151, 191), fill='#202020')
        artwork = np.asarray(image)
        printed = np.any(artwork[..., :3] != 255, axis=2) & (artwork[..., 3] > 0)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= 7)] = 255
        wave = (-2, -2, -1, 0, 1, 2, 2, 1, 0, -1)
        for x in range(68, 265):
            sheet[212:224, x] = 0
            sheet[212:219 + wave[(x - 68) % len(wave)], x] = 255

        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims', expects=1)
        output = np.asarray(stripped)
        self.assertEqual(details['sampled_paper_rim_trims'][0]['sampled_width_px'], 7)
        np.testing.assert_array_equal(output[printed], artwork[printed])
        edge = image.height - 1 - (output[::-1, 78:255, 3] > 0).argmax(axis=0)
        self.assertEqual(int(np.ptp(edge)), 0)
        self.assertLessEqual(abs(int(edge[0]) - 211), 1)

    def test_strip_rims_samples_inside_a_matted_white_edge(self):
        image = Image.new('RGBA', (350, 290))
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 45, 305, 235), fill='white')
        draw.rectangle((45, 45, 305, 158), fill='#134994')
        draw.rectangle((128, 180, 185, 202), fill='#202020')
        artwork = np.asarray(image)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= 11)] = 255
        member = sheet[..., 3] > 0
        depth = ndi.distance_transform_edt(np.pad(member, 1))[1:-1, 1:-1]
        sheet[depth == 1] = (232, 236, 239, 160)
        sheet[(depth == 1) & (np.arange(image.width) % 19 == 0)] = (203, 212, 235, 145)

        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims', expects=1)
        np.testing.assert_array_equal(np.asarray(stripped), artwork)
        self.assertEqual([(trim['method'], trim['sampled_width_px'])
                          for trim in details['sampled_paper_rim_trims']],
                         [('extrapolate over white', 11)])

    def test_strip_keeps_white_paper_behind_edge_aligned_square_print(self):
        image = Image.new('RGBA', (530, 260))
        draw = ImageDraw.Draw(image)
        for left, bottom in ((36, 203), (292, 220)):
            draw.rectangle((left, 50, left + 190, bottom), fill=(248, 248, 248, 254))
            draw.rectangle((left, 50, left + 190, 168), fill=(21, 60, 104, 254))
            for x in range(left + 18, left + 160, 23):
                draw.rectangle((x, 193, x + 7, 201), fill=(9, 9, 9, 254))
        artwork = np.asarray(image)
        depth = ndi.distance_transform_edt(artwork[..., 3] == 0)
        sheet = artwork.copy()
        sheet[(depth > 0) & (depth <= 3)] = (255, 255, 255, 240)
        paper = artwork[194:204, 36:227, 0] == 248
        sheet[194:204, 36:227, 3][paper] = 255

        result, details = run_stage(Image.fromarray(sheet), 'strip-rims', expects=2)
        pixels = np.asarray(result)
        self.assertGreater(details['restored_edge_print_backing_pixels'], 0)
        np.testing.assert_array_equal(pixels[194:204, 40:223, :3], artwork[194:204, 40:223, :3])
        self.assertTrue((pixels[202:204, 40:223, 3] > 0).all())
        self.assertFalse(pixels[204:209, 40:223].any())
        np.testing.assert_array_equal(pixels[:, 270:], artwork[:, 270:])

    def test_printed_keyline_colors_one_sticker_or_the_whole_sheet(self):
        image = Image.new('RGBA', (360, 220))
        draw = ImageDraw.Draw(image)
        for left in (24, 184):
            draw.rectangle((left, 42, left + 126, 166), fill='white')
            draw.rectangle((left + 5, 47, left + 121, 161), fill='#225499')
        source = self.root / 'keyline.png'
        image.save(source)
        before = np.asarray(image)
        plan = self.cli('--keyline', 2, '--sticker', 2, '--plan', source).stdout
        self.assertIn('2px gray keyline to sticker 2', plan)

        self.cli('--keyline', 2, '--sticker', 2, '--copy', source)
        with Image.open(source.with_name('keyline-clean.png')) as result:
            one = np.asarray(result)
        expected = before.copy()
        expected[42:167, 184:311, :3] = (160, 160, 160)
        expected[44:165, 186:309] = before[44:165, 186:309]
        np.testing.assert_array_equal(one, expected)

        self.cli('--keyline', 1, '--expects', 2, source)
        with Image.open(source) as result:
            both = np.asarray(result)
        for left in (24, 184):
            self.assertEqual(both[42, left + 15].tolist(), [160, 160, 160, 255])
            np.testing.assert_array_equal(both[43:166, left + 1:left + 126],
                                          before[43:166, left + 1:left + 126])
        np.testing.assert_array_equal(both[..., 3], before[..., 3])
        self.assertIn('unchanged', self.cli('--keyline', 1, source).stdout)

        self.assertNotIn('greater than 5px', self.cli('--keyline', 5, source).stderr)
        wide = self.cli('--keyline', 9, source)
        self.assertIn('greater than 5px', wide.stderr)
        self.assertIn('1 (5px), 2 (5px)', wide.stderr)
        with Image.open(source) as result:
            wide_art = np.asarray(result)
        np.testing.assert_array_equal(wide_art[..., 3], before[..., 3])
        self.assertEqual(wide_art[46, 40].tolist(), [160, 160, 160, 255])
        self.assertEqual(wide_art[47, 40].tolist(), [34, 84, 153, 255])
        self.assertNotEqual(self.cli('--keyline', 0, source, ok=False).returncode, 0)

    def test_strip_rims_removes_partial_white_stripes_along_bare_cream_artwork(self):
        image = Image.new('RGBA', (400, 280))
        draw = ImageDraw.Draw(image)
        draw.rectangle((42, 43, 357, 239), fill='#faf2e4')
        draw.rectangle((265, 43, 357, 63), fill='#0b774e')
        draw.rectangle((145, 102, 204, 115), fill='#161620')
        artwork = np.array(image)
        sheet = artwork.copy()
        sheet[38:43, 61:151] = (253, 253, 253, 255)
        sheet[240:245, 223:301] = (253, 253, 253, 255)

        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims')
        np.testing.assert_array_equal(np.asarray(stripped), artwork)
        self.assertEqual(details['sampled_edge_trims'][0]['rim_island_pixels'], 840)

    def test_patchy_rim_recovers_the_contour_across_a_white_printed_panel(self):
        image = Image.new('RGBA', (440, 300))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((45, 45, 390, 255), radius=25, fill='#087d43')
        draw.rectangle((45, 120, 390, 188), fill='#f6f3f0')
        draw.rectangle((90, 138, 320, 164), fill='#121212')
        draw.rounded_rectangle((45, 189, 390, 255), radius=25, fill='#edba16')
        draw.rectangle((45, 189, 390, 227), fill='#edba16')
        art = np.array(image.rotate(5, resample=Image.Resampling.NEAREST))
        member = art[..., 3] > 0
        distance = ndi.distance_transform_edt(~member)
        y = np.indices(member.shape)[0]
        remainder = (distance > 0) & (distance <= 15) & (y >= 82)
        art[remainder] = 255
        core = strip_patchy_panel_rim(art[..., :3], member | remainder, 24)
        self.assertTrue(core[member].all())
        self.assertFalse((core & remainder & (distance > 2)).any())
        source = Image.fromarray(art)
        stamped = source.copy()
        stamped.info['stixcut-cleanup'] = cleanup_stamp(stamped, 5, 5, 24, None, None)
        manual, _ = run_planned_cleanup(source, 5, 5, 24, None, lambda _: None, expects=1)
        for input_image in (source, stamped):
            default, report = execute_pipeline(input_image, ['all'], 5, 5, 24, None, lambda _: None)
            self.assertEqual([stage['stage'] for stage in report['stages']],
                             ['make-transparent', 'strip-rims', 'layout', 'add-rims'])
            np.testing.assert_array_equal(np.asarray(default), np.asarray(manual))

    def test_cut_mask_previews_the_actual_rim_or_fixed_cut(self):
        image = Image.new('RGBA', (360, 220))
        draw = ImageDraw.Draw(image)
        for left in (24, 184):
            draw.rectangle((left, 42, left + 126, 166), fill='white')
            draw.rectangle((left + 5, 47, left + 121, 161), fill='#225499')
        before = np.asarray(image)[..., 3] > 0
        for name, flags in (('rim', ()), ('fixed', ('--sticker', 2, '--cut', 3))):
            with self.subTest(mode=name):
                source = self.root / f'{name}.png'
                image.save(source)
                original = source.read_bytes()
                mask_path = source.with_name(f'{name}-cut-mask.png')
                plan = self.cli('--cut-mask', '--plan', *flags, source)
                self.assertIn(mask_path.name, plan.stdout)
                self.assertFalse(mask_path.exists())

                preview = self.cli('--cut-mask', *flags, source)
                self.assertIn(mask_path.name, preview.stdout)
                self.assertFalse((self.root / '.originals').exists())
                self.assertEqual(source.read_bytes(), original)
                Image.new('L', image.size).save(mask_path)
                replaced = self.cli('--cut-mask', *flags, source)
                self.assertIn(f'INFO {source.name}: Replaced existing cut mask {mask_path.name}', replaced.stdout)
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse((self.root / '.originals').exists())

                self.cli(*(flags or ('--strip-rims',)), '--copy', source)
                with Image.open(source.with_name(f'{name}-clean.png')) as cut:
                    removed = before & (np.asarray(cut)[..., 3] == 0)
                with Image.open(mask_path) as mask:
                    self.assertEqual(mask.mode, 'L')
                    self.assertEqual(mask.size, image.size)
                    np.testing.assert_array_equal(np.asarray(mask), removed.astype(np.uint8) * 255)
                self.assertTrue(removed.any())

    def test_selects_sticker_lists_and_ranges_across_edit_stages(self):
        for flags in (('--strip-rims',), ('--polish',), ('--cleanup',),
                      ('--border', '5'), ('--add-rims',), ('--keyline', '2'),
                      ('--cut', '2')):
            with self.subTest(flags=flags):
                image = Image.new('RGBA', (600, 180))
                draw = ImageDraw.Draw(image)
                for x in (25, 165, 305, 445):
                    if flags[0] in ('--strip-rims', '--polish', '--keyline'):
                        draw.rectangle((x - 5, 35, x + 105, 135), fill='white')
                    draw.rectangle((x, 40, x + 100, 130), fill='#355682')
                    if flags[0] == '--cleanup':
                        draw.rectangle((x + 15, 37, x + 34, 39), fill=(230, 230, 235, 220))
                    if flags[0] == '--polish':
                        for xx in range(x + 17, x + 85, 4):
                            draw.line((xx, 32, xx, 36), fill='white')
                source = self.root / f'{flags[0][2:]}.png'
                image.save(source)
                original = np.asarray(image)
                options = (*flags, '--sticker', '1,3-4', '--sticker', '4')
                self.assertIn('--sticker 1,3-4', self.cli(*options, '--plan', source).stdout)
                self.cli(*options, '--copy', source)
                with Image.open(source.with_stem(source.stem + '-clean')) as edited:
                    output = np.asarray(edited)
                for number, start in enumerate(range(0, 560, 140), 1):
                    region = np.s_[:, start:start + 140]
                    self.assertEqual(np.array_equal(output[region], original[region]), number == 2)
                self.assertIn('Sticker 5 was requested',
                              self.cli(*flags, '--sticker', '3-100000000000000000000', source, ok=False).stderr)

    def test_cut_mask_supports_range_and_group_widths(self):
        image = Image.new('RGBA', (540, 180))
        draw = ImageDraw.Draw(image)
        for x in (20, 150, 280, 410):
            draw.rectangle((x, 40, x + 90, 130), fill='#355682')
        source = self.root / 'grouped.png'
        image.save(source)
        flags = ('--sticker', '1-2', '--cut', '3', '--sticker', '4', '--cut', '5')
        self.cli(*flags, '--cut-mask', source)
        with Image.open(source.with_stem('grouped-cut-mask')) as preview:
            mask = np.asarray(preview) > 0
        self.assertTrue(mask[80, 20:23].all())
        self.assertFalse(mask[80, 23])
        self.assertTrue(mask[80, 150:153].all())
        self.assertFalse(mask[80, 280:371].any())
        self.assertTrue(mask[80, 410:415].all())
        self.assertFalse(mask[80, 415])
        with Image.open(source) as unchanged:
            np.testing.assert_array_equal(unchanged, image)
        self.cli(*flags, '--sticker', '2', '--cut', '4', source, ok=False)
        for invalid in ('0', '4-2', '2,,3'):
            self.assertNotEqual(self.cli('--cut', 1, '--sticker', invalid, source, ok=False).returncode, 0)

    def test_cleans_a_tinted_scrap_hanging_from_a_thin_white_stem(self):
        rgba = np.zeros((190, 240, 4), dtype=np.uint8)
        rgba[25:120, 28:212] = (11, 90, 174, 255)
        # The second accent is opaque print extending directly from the body.
        rgba[120:128, 62:66] = (11, 90, 174, 255)
        rgba[120:132, 114:117] = 255
        rgba[132, 105:135] = (238, 235, 225, 100)
        rgba[132, 121:130] = (75, 66, 30, 255)
        rgba[133:138, 115:125] = (218, 214, 205, 100)
        for stage in ('cleanup', 'strip-rims'):
            with self.subTest(stage=stage):
                image, details = run_stage(Image.fromarray(rgba), stage)
                output = np.asarray(image)
                self.assertFalse(output[120:138, 105:135, 3].any())
                np.testing.assert_array_equal(output[:120], rgba[:120])
                np.testing.assert_array_equal(output[120:128, 62:66], rgba[120:128, 62:66])
                self.assertGreater(details['attached_rim_trace_pixels_removed'], 0)

    def test_numbered_manual_cuts_preview_and_use_individual_widths(self):
        image = Image.new('RGBA', (300, 180))
        draw = ImageDraw.Draw(image)
        draw.rectangle((12, 13, 84, 67), fill='#1d5aff')
        draw.rectangle((107, 19, 226, 73), fill='#7f1500')
        draw.rectangle((144, 32, 168, 49), fill=(0, 0, 0, 0))
        draw.rectangle((33, 91, 127, 163), fill='#ebba16')
        source = self.root / 'manual.png'
        image.save(source)
        original = source.read_bytes()
        flags = ('--sticker', 2, '--cut', 5, '--sticker', 3, '--cut', 2, '--grid', '2.1')
        plan = self.cli('--plan', *flags, source)
        self.assertIn('Sticker layout', plan.stdout)
        self.assertIn('+---', plan.stdout)
        self.assertIn('--sticker 2 --cut 5 --sticker 3 --cut 2', plan.stdout)
        self.assertNotIn('row 1, column 2', plan.stdout)
        self.assertNotIn('Destination:', plan.stdout)
        self.assertNotIn('Save a backup', plan.stdout)
        self.assertEqual(source.read_bytes(), original)
        self.assertNotEqual(self.cli('--sticker', 4, '--cut', 2, source, ok=False).returncode, 0)
        self.assertEqual(source.read_bytes(), original)
        self.cli(*flags, source)

        expected = np.array(image)
        expected[19:73 + 1, 107:226 + 1] = 0
        expected[91:163 + 1, 33:127 + 1] = 0
        expected[24:69, 112:222] = (127, 21, 0, 255)
        expected[32:50, 144:169] = 0
        expected[93:162, 35:126] = (235, 186, 22, 255)
        with Image.open(source) as result:
            np.testing.assert_array_equal(np.asarray(result), expected)

    def test_cut_without_a_number_applies_one_width_to_all_stickers(self):
        image = Image.new('RGBA', (400, 200))
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 35, 135, 150), fill='#bb184c')
        draw.rectangle((220, 35, 227, 150), fill='#154474')
        source = self.root / 'all-stickers.png'
        image.save(source)
        original = source.read_bytes()

        plan = self.cli('--cut', 3, '--plan', source).stdout
        self.assertIn('Cut 3px off every sticker', plan)
        self.assertIn('Sticker layout', plan)
        self.assertNotIn('--sticker', plan)
        failed = self.cli('--cut', 5, source, ok=False)
        self.assertIn('would remove sticker 2 entirely', failed.stderr)
        self.assertEqual(source.read_bytes(), original)

        self.cli('--cut', 3, source)
        expected = np.zeros((200, 400, 4), dtype=np.uint8)
        expected[38:148, 33:133] = (187, 24, 76, 255)
        expected[38:148, 223:225] = (21, 68, 116, 255)
        with Image.open(source) as result:
            np.testing.assert_array_equal(np.asarray(result), expected)

    def test_manual_cut_numbers_artwork_instead_of_nearly_transparent_fragments(self):
        image = Image.new('RGBA', (440, 280))
        draw = ImageDraw.Draw(image)
        draw.rectangle((380, 4, 400, 8), fill=(255, 255, 255, 1))
        draw.rectangle((20, 100, 390, 150), fill=(255, 255, 255, 1))
        draw.rectangle((35, 55, 170, 220), fill='#bb184c')
        draw.rectangle((230, 65, 375, 215), fill='#154474')
        source = self.root / 'faint-matte.png'
        image.save(source)

        self.cli('--sticker', 1, '--cut', 5, '--expects', 2, '--debug', source)
        report = json.loads(source.with_name('faint-matte-report.json').read_text())
        self.assertEqual(report['stages'][0]['details']['cuts'][0]['column'], 1)
        expected = np.array(image)
        expected[55:221, 35:171] = 0
        expected[60:216, 40:166] = (187, 24, 76, 255)
        with Image.open(source) as result:
            np.testing.assert_array_equal(np.asarray(result), expected)

    def test_border_without_width_selects_the_border_stage(self):
        source = self.root / 'border-width.png'
        self.draw_sheet(source)
        for flags, stage, width in (
                (('--border',), 'border', 5),
                (('--border=4',), 'add-rims', 4),
                (('--step', 'border', '--border', '7'), 'border', 7),
                (('--border', '7', '--border-only'), 'border', 7)):
            with self.subTest(flags=flags):
                self.cli('--copy', '--debug', *flags, source)
                report_path = source.with_name('border-width-report.json')
                report = json.loads(report_path.read_text())
                self.assertEqual(report['stages'][-1]['stage'], stage)
                output = source.with_name('border-width-clean.png')
                if stage == 'border':
                    self.assertEqual(report['stages'][-1]['details']['border_px'], width)
                else:
                    self.geometry(output, 3, border=width)
                output.unlink()
        plan = self.cli('--border', '--border', 7, '--plan', source).stdout
        self.assertIn('--step border --border 7', plan)
        invalid = self.cli('--border', '1.5', source, ok=False)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('--border requires an integer value', invalid.stderr)

    def test_help_can_explain_selected_flags_without_values(self):
        for flags in (('--grid', '--help'), ('-h', '--grid'), ('--grid=3x2', '--help')):
            with self.subTest(flags=flags):
                output = self.cli(*flags).stdout
                self.assertIn('ROWSxCOLUMNS (rows first)', output)
                self.assertIn('3 rows of 2 stickers', output)
                self.assertIn('3 in the top row, 4 in the middle, 3 in the bottom', output)
                self.assertNotIn('--revert', output)
        split = self.cli('sheet.png', '--split', '--help').stdout
        self.assertIn('cleanup "sheet.png" --split --plan', split)
        self.assertIn('cleanup "sheet.png" --split --grid 2x4 --expects 8 --gap 5 --copy', split)
        self.assertIn('--force permits cuts through printed pixels', split)
        self.assertIn('--step separate is equivalent to --split', split)
        options = self.cli('--revert', '--strip-only', '--help').stdout
        self.assertIn('--revert [N]', options)
        self.assertIn('--strip', options)
        self.assertNotIn('--grid', options)
        general = self.cli('--help').stdout
        self.assertIn('--grid --help', general)
        self.assertIn('Run --strip-background followed by --strip-rims', self.cli('--strip', '--help').stdout)
        self.assertIn('Run --strip-background, then identify and count',
                      self.cli('--make-transparent', '--help').stdout)
        for current, old in (('--strip-rims', '--strip-only'), ('--strip-background', '--background-only'),
                             ('--border', '--border-only'), ('--split', '--separate-only'),
                             ('--polish', '--polish-only')):
            self.assertNotIn(old, general)
            self.assertIn(current, self.cli(old, '--help').stdout)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_strip_runs_background_then_rims_on_an_opaque_sheet(self):
        source = self.root / 'combined.png'
        manual = self.root / 'manual.png'
        shapes = self.root / 'shapes.png'
        image = Image.new('RGB', (400, 260), '#633c81')
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 40, 185, 214), fill='white')
        draw.rectangle((40, 45, 180, 209), fill='#ce193c')
        draw.rectangle((220, 40, 365, 214), fill='white')
        draw.rectangle((225, 45, 360, 209), fill='#07327e')
        image.save(source)
        image.save(manual)
        image.save(shapes)

        self.cli('--strip-background', manual)
        self.cli('--make-transparent', '--debug', shapes)
        with Image.open(manual) as background, Image.open(shapes) as identified:
            np.testing.assert_array_equal(np.asarray(background), np.asarray(identified))
        report = json.loads(shapes.with_name('shapes-report.json').read_text())
        self.assertEqual(report['stages'][0]['details']['sticker_count'], 2)

        self.cli('--strip-rims', manual)
        self.cli('--strip', '--expects', 2, source)
        with Image.open(source) as combined, Image.open(manual) as separate:
            expected = np.zeros((260, 400, 4), dtype=np.uint8)
            expected[45:210, 40:181] = (206, 25, 60, 255)
            expected[45:210, 225:361] = (7, 50, 126, 255)
            np.testing.assert_array_equal(np.asarray(combined), np.asarray(separate))
            np.testing.assert_array_equal(np.asarray(combined), expected)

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
                separated = details['separation_seam_pixels'] or details.get('shared_white_rim_pixels', 0)
                self.assertEqual(bool(separated), join != 'gap')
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
        self.assertIn('unchanged', self.cli('--strip', output).stdout)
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

        polish = self.cli('--polish', '--copy', '--debug', source)
        self.assertIn('Skipped sticker 3 (visible exterior line or shadow)', polish.stderr)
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
                              ['redraw', 'redraw', 'redraw'])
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

    def test_strip_owner_rims_measures_around_a_verified_split(self):
        outline = Image.new('L', (420, 360))
        ImageDraw.Draw(outline).ellipse((8, 8, 406, 347), fill=255)
        sticker = np.asarray(outline) > 0
        depth = ndi.distance_transform_edt(sticker)
        y, x = np.ogrid[:360, :420]
        artwork = depth >= 10
        colored_art = artwork & ((x < 227) | (y > 265))
        # Separation has already exposed part of the blue edge.
        seam = sticker & ~artwork & (y < 23) & (x >= 140) & (x < 203)
        owner = sticker & ~seam
        rgba = np.zeros((*sticker.shape, 4), dtype=np.uint8)
        rgba[owner] = (253, 253, 253, 253)
        rgba[owner & ~artwork & (depth > 2), :3] = (239, 239, 239)
        rgba[artwork] = (248, 242, 233, 253)
        rgba[colored_art] = (11, 90, 174, 253)

        self.assertIs(strip_uniform_alpha_rim(rgba, owner, 24), owner)
        removed, _ = strip_owner_rims(rgba, owner.astype(int), 24, detect_tinted=True,
                                      verified_seam=seam)
        np.testing.assert_array_equal(owner & ~removed, artwork)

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

        for layer in (5, 7):
            shaded_band = np.flatnonzero((depth >= layer) & (depth < layer + 1))
            rgba.reshape(-1, 4)[shaded_band[:round(.15 * len(shaded_band))]] = (245, 245, 245, 253)
        np.testing.assert_array_equal(strip_uniform_alpha_rim(rgba, sticker, 24), artwork)

        rgba[26, 160] = (31, 31, 31, 253)
        stripped = strip_uniform_alpha_rim(rgba, sticker, 24)
        self.assertTrue(stripped[26, 160])
        self.assertTrue(stripped[artwork].all())
        self.assertFalse(stripped[20:25, 160].any())
        rgba[26, 160] = (253, 253, 253, 253)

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
        # Radiate builds the requested 5px rim from the y=71 artwork edge.
        np.testing.assert_array_equal(pixels[66:71, 136, :3], np.full((5, 3), 255))
        self.assertEqual(pixels[65, 136, 3], 0)
        np.testing.assert_array_equal(pixels[104:134, 85:116], np.asarray(image)[104:134, 85:116])
        np.testing.assert_array_equal(pixels[194:202, 129:138, 3], np.asarray(image)[194:202, 129:138, 3])
        report = json.loads(source.with_name('translucent-join-report.json').read_text())
        actions = report['stages'][-1]['details']['border_actions']
        self.assertTrue(all(action['action'] == 'redraw' for action in actions))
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
        self.assertIn('converted suspected non-white die-cut borders on stickers 1 and 2', run.stderr)
        output = original.with_name('baked-paper-clean.png')
        self.geometry(output, 2)
        with Image.open(output) as cleaned:
            actual = np.asarray(cleaned)
            np.testing.assert_array_equal(actual[66:265, 48:237, :3], np.asarray(image)[66:265, 48:237])
            self.assertEqual(actual[51, 80, 3], 0)
        report = json.loads(original.with_name('baked-paper-report.json').read_text())
        rims = report['stages'][-1]['details']['replaced_white_borders']
        self.assertEqual(len(rims), 2)
        self.assertTrue(all(rim.get('tinted_rim_pixels', 0) > 8_000 for rim in rims))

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

    def test_cleanup_and_strip_remove_detached_colored_contours(self):
        image = Image.new('RGBA', (660, 320))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 42, 292, 278), radius=26, fill='#062d15')
        draw.rounded_rectangle((352, 45, 615, 272), radius=41, fill='#062d15')
        draw.ellipse((95, 103, 225, 216), fill=(0, 0, 0, 0))
        draw.rectangle((137, 138, 178, 179), fill=(226, 255, 9, 65))
        draw.rectangle((320, 124, 331, 153), fill=(230, 123, 8, 85))
        artwork = np.array(image)
        body = ndi.binary_fill_holes(artwork[..., 3] >= 245)
        distance = ndi.distance_transform_edt(~body)
        sheet = artwork.copy()
        ghost = (distance >= 12) & (distance < 13) & (artwork[..., 3] == 0)
        sheet[ghost] = (105, 249, 20, 18)
        sheet[ghost & (np.indices(ghost.shape)[0] < 27)] = (245, 13, 165, 185)
        sheet[6, 14] = (40, 250, 5, 1)

        for flag in ('--cleanup', '--strip'):
            with self.subTest(flag=flag):
                source = self.root / f'{flag[2:]}.png'
                Image.fromarray(sheet).save(source)
                self.cli(flag, '--debug', source)
                with Image.open(source) as output:
                    np.testing.assert_array_equal(np.asarray(output), artwork)
                report = json.loads(source.with_name(f'{source.stem}-report.json').read_text())
                self.assertEqual(report['stages'][0]['details']['detached_contour_fringe_pixels'],
                                 int(ghost.sum()) + 1)

    def test_strip_clears_a_short_bright_arc_and_a_thin_edge_trace(self):
        image = Image.new('RGBA', (660, 320))
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 45, 292, 278), fill='#062d15')
        draw.rectangle((352, 45, 615, 272), fill='#062d15')
        draw.rectangle((388, 45, 580, 140), fill=IVORY)
        artwork = np.array(image)
        sheet = artwork.copy()
        sheet[44, 35:293] = sheet[279, 35:293] = (210, 215, 212, 253)
        for left in range(55, 250, 3):
            sheet[33, left:left + 2] = (213, 217, 215, 172)
        sheet[170:173, 338:343] = (125, 242, 36, 6)
        sheet[171, 340, 3] = 32
        source = self.root / 'partially-stripped.png'
        Image.fromarray(sheet).save(source)

        self.cli('--strip', '--debug', source)
        with Image.open(source) as output:
            np.testing.assert_array_equal(np.asarray(output), artwork)
        self.assertIn('unchanged', self.cli('--strip', source).stdout)

    def test_strip_and_cleanup_clear_a_near_opaque_outline_joining_two_stickers(self):
        image = Image.new('RGBA', (660, 360))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 40, 292, 305), radius=26, fill='#062d15')
        draw.rounded_rectangle((316, 47, 611, 307), radius=36, fill='#062d15')
        draw.rectangle((85, 110, 190, 148), fill='#e6ff00')
        draw.rectangle((385, 175, 520, 207), fill='white')
        artwork = np.array(image)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        sheet = artwork.copy()
        # The ghost is a continuous exterior shape with dark, translucent
        # matte around its near-opaque spine. The two printed bodies are clear.
        sheet[(distance > 10) & (distance < 16)] = (73, 125, 65, 25)
        sheet[(distance >= 11.5) & (distance < 12.7)] = (225, 229, 227, 253)
        sheet[25, 150] = (53, 135, 54, 6)
        sheet[24, 150] = (90, 129, 85, 40)
        self.assertEqual(ndi.label(sheet[..., 3] > 0, np.ones((3, 3)))[1], 3)

        for flag in ('--strip', '--cleanup'):
            with self.subTest(flag=flag):
                source = self.root / f'opaque-outline-{flag[2:]}.png'
                Image.fromarray(sheet).save(source)
                self.cli(flag, source)
                with Image.open(source) as result:
                    np.testing.assert_array_equal(np.asarray(result), artwork)

    def test_strip_corrects_pale_matte_on_the_artwork_contour(self):
        image = Image.new('RGBA', (430, 330))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((50, 45, 376, 284), radius=39, fill=(12, 53, 26, 253))
        draw.rounded_rectangle((70, 65, 356, 264), radius=25, outline='#dcff05', width=5)
        draw.ellipse((152, 113, 275, 210), fill='#ff7100')
        artwork = np.array(image)
        member = artwork[..., 3] > 0
        edge = member & ~ndi.binary_erosion(member)
        exterior = artwork.copy()
        exterior[edge, :3] = np.rint(artwork[edge, :3] * .55 + 255 * .45).astype(np.uint8)
        source = self.root / 'matted-contour.png'
        Image.fromarray(exterior).save(source)
        self.cli('--strip', '--debug', source)

        with Image.open(source) as result:
            np.testing.assert_array_equal(np.asarray(result), artwork)
        report = json.loads(source.with_name('matted-contour-report.json').read_text())
        self.assertEqual(report['stages'][0]['details']['dematted_edge_pixels'], int(edge.sum()))
        self.assertIn('unchanged', self.cli('--strip', source).stdout)

    def test_strip_tracks_a_doubled_white_rim_with_a_dark_separator(self):
        image = Image.new('RGBA', (470, 330))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((60, 50, 390, 280), radius=35, fill='#0a87df')
        draw.line((125, 101, 323, 101), fill='#151518', width=3)
        draw.rectangle((130, 120, 170, 155), fill='white')
        artwork = np.array(image)
        member = artwork[..., 3] > 0
        distance = ndi.distance_transform_edt(~member)
        y, x = np.ogrid[:330, :470]
        doubled = (distance > 5) & (distance <= 11) & (y < 49) & (abs(x - 225) < 18)
        sheet = artwork.copy()
        sheet[((distance > 0) & (distance <= 5)) | doubled] = 255
        sheet[doubled & (distance >= 7) & (distance <= 8)] = (8, 8, 8, 255)
        np.testing.assert_array_equal(perimeter_artwork(sheet, sheet[..., 3] > 0, 24), member)
        source = self.root / 'doubled-white-rim.png'
        Image.fromarray(sheet).save(source)
        self.cli('--strip', source)

        with Image.open(source) as result:
            np.testing.assert_array_equal(np.asarray(result), artwork)
        self.cli('--border', source)
        with Image.open(source) as result:
            bordered = np.asarray(result)
        expected = ndi.binary_dilation(member, structure=np.ones((3, 3)), iterations=5)
        np.testing.assert_array_equal(bordered[..., 3] > 0, expected)
        np.testing.assert_array_equal(bordered[member], artwork[member])
        self.assertTrue(np.all(bordered[expected & ~member] == 255))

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
        self.assertIn('non-white die-cut borders on stickers 1, 2 and 3', result.stderr)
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

    def test_strip_removes_a_yellow_cream_rim_beneath_white(self):
        source = self.root / 'strip-cream.png'
        image = Image.new('RGBA', (616, 352))
        draw = ImageDraw.Draw(image)
        cream = (251, 241, 201, 255)
        draw.rectangle((36, 36, 273, 293), fill='white')
        draw.rectangle((41, 41, 268, 288), fill=cream)
        draw.rectangle((50, 50, 259, 279), fill='#182129')
        draw.rectangle((55, 55, 254, 274), fill=cream)
        image.save(source)

        result = self.cli('--strip', source)
        self.assertIn('non-white die-cut borders on sticker 1', result.stderr)
        with Image.open(source) as stripped:
            actual = np.array(stripped)
        expected = np.array(image)
        expected[:50] = expected[280:] = 0
        expected[:, :50] = expected[:, 260:] = 0
        np.testing.assert_array_equal(actual, expected)
        self.assertIn('unchanged', self.cli('--strip', source).stdout)

    def test_shared_white_rims_are_removed_before_spacing(self):
        image = Image.new('RGBA', (620, 360))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 40, 252, 255), radius=26, fill='#25448f')
        draw.rounded_rectangle((267, 85, 491, 299), radius=26, fill=IVORY)
        draw.rectangle((77, 99, 132, 145), fill='white')
        draw.line((270, 110, 270, 265), width=2, fill='#142640')
        artwork = np.array(image)
        mask = artwork[..., 3] > 0
        distance = ndi.distance_transform_edt(~mask)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= 10)] = 255
        sheet[(distance > 10) & (distance <= 12)] = (255, 255, 255, 60)
        sheet[(distance > 12) & (distance <= 13)] = (210, 211, 209, 115)
        # This nearly opaque line is part of the joined rim until the white
        # collar comes off. A new rim must never be drawn around it.
        sheet[32, 57:225] = (223, 224, 222, 243)
        self.assertEqual(ndi.label(sheet[..., 3] >= 192)[1], 1)
        source = self.root / 'overlapping-white-rims.png'
        Image.fromarray(sheet).save(source)

        self.cli('--strip', '--copy', '--debug', source)
        stripped = source.with_name('overlapping-white-rims-clean.png')
        with Image.open(stripped) as result:
            np.testing.assert_array_equal(np.asarray(result), artwork)

        self.cli('--expects', 2, '--debug', source)
        geometry = measure(source, 2)
        self.assertTrue(geometry['exact_count'], geometry)
        self.assertGreaterEqual(geometry['gap'], 5)
        report = json.loads(source.with_name('overlapping-white-rims-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertGreater(details['shared_white_rim_pixels'], 0)
        self.assertGreaterEqual(details['detached_contour_fringe_pixels'], 168)
        self.assertEqual(details['bridge_pixels'], 0)
        self.assertEqual(details['separation_artwork_pixels'], 0)
        with Image.open(source) as result:
            cleaned = np.asarray(result)
        for placement in details['placements']:
            left, top, right, bottom = placement['source_box']
            x, y = map(int, placement['artwork_origin'])
            original = artwork[top:bottom, left:right]
            printed = original[..., 3] > 0
            self.assertTrue(printed[0].any())
            rendered = cleaned[y:y + bottom - top, x:x + right - left]
            np.testing.assert_array_equal(rendered[printed], original[printed])

    def test_bright_shared_rims_separate_three_near_white_stickers(self):
        image = Image.new('RGBA', (440, 590))
        draw = ImageDraw.Draw(image)
        for top in (38, 208, 378):
            draw.rounded_rectangle((58, top, 380, top + 158), radius=23, fill=(250, 249, 247, 255))
            draw.rectangle((113, top + 2, 161, top + 19), fill='#1b4692')
            draw.rectangle((225, top + 138, 292, top + 156), fill='#b90b42')
        artwork = np.asarray(image)[..., 3] > 0
        depth = ndi.distance_transform_edt(~artwork)
        sheet = np.array(image)
        sheet[(depth > 0) & (depth <= 8)] = 255
        member = sheet[..., 3] > 0
        original, count = ndi.label(member, np.ones((3, 3)))
        self.assertEqual(count, 1)
        distance = ndi.distance_transform_edt(member)

        split, count = split_pale_joins(sheet, member, original, distance, count)
        self.assertIsNotNone(split)
        pieces, seam = split
        self.assertEqual(count, 3)
        self.assertEqual(ndi.label(pieces, np.ones((3, 3)))[1], 3)
        self.assertTrue(pieces[artwork].all())
        details = separation_details(sheet, seam, distance)
        self.assertEqual(details['separation_rim_only_pixels'], int(seam.sum()))

    def test_shared_rim_detection_keeps_a_printed_white_stripe(self):
        image = Image.new('RGBA', (620, 360))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((30, 30, 500, 300), radius=24, fill='white')
        draw.rounded_rectangle((38, 38, 492, 292), radius=16, fill='#25448f')
        draw.rectangle((257, 38, 273, 292), fill='white')

        rims, _ = shared_white_rims(np.asarray(image), 24)
        self.assertFalse(rims.any())

    def test_three_stickers_joined_by_shaded_rims_keep_all_printed_pixels(self):
        image = Image.new('RGBA', (600, 460))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((45, 40, 275, 230), radius=15, fill='#173968')
        draw.rounded_rectangle((287, 45, 549, 227), radius=16, fill='#faf5f1')
        draw.rectangle((410, 65, 472, 170), fill='#c51b4f')
        draw.rounded_rectangle((72, 242, 521, 398), radius=15, fill='#faf5f1')
        draw.rectangle((96, 280, 250, 350), fill='#294277')
        art = np.array(image)
        distance = ndi.distance_transform_edt(art[..., 3] == 0)
        sheet = art.copy()
        sheet[(distance > 0) & (distance <= 8)] = (253, 253, 253, 255)
        sheet[(distance > 0) & (distance <= 2)] = (243, 242, 241, 255)

        cut, verified = shared_white_rims(sheet, 24)
        self.assertFalse((cut & (art[..., 3] > 0)).any())
        self.assertEqual(ndi.label(verified, np.ones((3, 3)))[1], 3)
        source = self.root / 'three-shaded-rims.png'
        Image.fromarray(sheet).save(source)
        plan = self.cli('--grid', '2.1', '--plan', source).stdout
        line = next(line for line in plan.splitlines() if 'Source anchor points' in line)
        anchors = json.loads(line.split("'")[1])
        self.assertEqual(len(anchors), 3)
        for x, y in anchors:
            self.assertGreater(art[round(y * 459), round(x * 599), 3], 0)

    def test_full_cleanup_separates_white_and_shaded_rim_joins_on_the_same_sheet(self):
        image = Image.new('RGBA', (630, 530))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((40, 25, 265, 183), 15, fill=(34, 73, 124, 254))
        draw.rounded_rectangle((274, 25, 544, 183), 16, fill=(190, 55, 40, 254))
        draw.rounded_rectangle((45, 205, 275, 365), 15, fill=(23, 57, 104, 254))
        draw.rounded_rectangle((287, 210, 549, 363), 16, fill=(250, 245, 241, 254))
        draw.rectangle((410, 230, 472, 300), fill=(197, 27, 79, 254))
        draw.rounded_rectangle((72, 377, 521, 493), 15, fill=(250, 245, 241, 254))
        draw.rectangle((96, 415, 250, 470), fill=(41, 66, 119, 254))
        artwork = np.asarray(image)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        lower_row = np.arange(image.height)[:, None] >= 195
        width = np.where(lower_row, 8, 7)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= width)] = (253, 253, 253, 254)
        sheet[(distance > width) & (distance <= width + 2)] = (244, 244, 244, 129)
        sheet[lower_row & (distance > 0) & (distance <= 2)] = (243, 242, 241, 254)
        self.assertEqual(ndi.label(sheet[..., 3] > 0, np.ones((3, 3)))[1], 2)

        source = self.root / 'mixed-shared-rims.png'
        Image.fromarray(sheet).save(source)
        self.cli('--copy', source)
        cleaned = source.with_name('mixed-shared-rims-clean.png')
        self.geometry(cleaned, 5)
        self.assertGreaterEqual(measure(cleaned, 5)['gap'], 5)
        staged, _ = run_planned_cleanup(Image.fromarray(sheet), 5, 5, 24, None, lambda _: None, expects=5)
        with Image.open(cleaned) as result:
            np.testing.assert_array_equal(np.asarray(result), np.asarray(staged))

    def test_uneven_white_rim_is_removed_without_cutting_the_cream_panel(self):
        image = Image.new('RGBA', (440, 350))
        draw = ImageDraw.Draw(image)
        draw.polygon(((65, 45), (365, 45), (215, 312)), fill='#183c57')
        draw.polygon(((107, 120), (323, 120), (291, 178), (139, 178)), fill='#f6f1eb')
        art = np.array(image)
        artwork = art[..., 3] > 0
        yy = np.indices(artwork.shape)[0]
        distance = ndi.distance_transform_edt(~artwork)
        rim = ~artwork & (distance <= np.where(yy < 105, 5, 12))
        art[rim] = 255
        np.testing.assert_array_equal(strip_uneven_white_rim(art[..., :3], artwork | rim, 24), artwork)

    def test_shared_rim_removal_keeps_cream_backing_and_a_printed_divider(self):
        image = Image.new('RGBA', (620, 340))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 42, 245, 266), radius=22, fill='#213c71')
        draw.rounded_rectangle((260, 62, 560, 281), radius=14, fill='#14171a')
        draw.rectangle((261, 228, 559, 232), fill=(250, 243, 228, 255))
        draw.rectangle((261, 233, 559, 266), fill='#087449')
        artwork = np.array(image)
        right = (np.indices(artwork.shape[:2])[1] >= 260) & (artwork[..., 3] > 0)
        reach = ndi.distance_transform_edt(~right)
        cream = (reach > 0) & (reach <= 7) & (artwork[..., 3] == 0)
        sheet = artwork.copy()
        sheet[cream] = (250, 243, 228, 255)
        distance = ndi.distance_transform_edt(sheet[..., 3] == 0)
        sheet[(distance > 0) & (distance <= 6)] = 255

        rims, verified = shared_white_rims(sheet, 24)
        self.assertFalse((rims & cream & (reach <= 4)).any())
        self.assertTrue(rims[distance > 0].any())
        self.assertTrue(verified[228:233, 270:550].all())
        self.assertFalse(rims[228:233, 270:550].any())
        self.assertEqual(ndi.label(verified, np.ones((3, 3)))[1], 2)

    def test_shared_rim_cleanup_preserves_an_interior_keyline_and_discards_detached_trace(self):
        image = Image.new('RGBA', (620, 360))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((35, 40, 252, 255), radius=26, fill='#142640')
        draw.rounded_rectangle((267, 85, 491, 299), radius=26, fill=IVORY)
        draw.rectangle((160, 51, 160, 244), fill=(250, 248, 247, 255))
        artwork = np.array(image)
        distance = ndi.distance_transform_edt(artwork[..., 3] == 0)
        sheet = artwork.copy()
        sheet[(distance > 0) & (distance <= 10)] = 255
        # Tint one line of the old rim so a color-only pass leaves it behind.
        sheet[305, 295:463] = (166, 171, 175, 138)

        rims, verified = shared_white_rims(sheet, 24)
        self.assertTrue(rims.any())
        self.assertTrue(verified[80:220, 160].all())
        self.assertFalse(rims[80:220, 160].any())
        result, report = execute_pipeline(Image.fromarray(sheet), ['all'], 5, 5, 24, None,
                                          lambda _: None, expects=2)
        details = report['stages'][-1]['details']
        self.assertEqual(details['bridge_pixels'], 0)
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertGreaterEqual(details['minimum_transparent_gap_px'], 5)
        left = min(details['placements'], key=lambda x: x['source_box'][0])
        x, y = map(int, left['artwork_origin'])
        sx, sy = left['source_box'][:2]
        np.testing.assert_array_equal(np.asarray(result)[y + 80 - sy:y + 220 - sy, x + 160 - sx],
                                      artwork[80:220, 160])

        with patch('sheet_cleanup.arrange') as layout:
            with self.assertRaisesRegex(ValueError, 'Rim stripping: Expected 3 separate stickers, found 2'):
                execute_pipeline(Image.fromarray(sheet), ['all'], 5, 5, 24, None, lambda _: None, expects=3)
            layout.assert_not_called()

    def test_staged_cleanup_stops_before_layout_when_the_strip_count_is_wrong(self):
        image = Image.new('RGBA', (520, 300))
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 60, 205, 230), fill='#192b4b')
        draw.rectangle((280, 65, 460, 235), fill='#ed195a')
        with patch('sheet_cleanup.arrange') as layout:
            with self.assertRaisesRegex(ValueError, 'Rim stripping: Expected 3 separate stickers, found 2'):
                run_planned_cleanup(image, 5, 5, 24, None, lambda _: None, expects=3)
            layout.assert_not_called()

    def test_reported_sheets_split_into_eight_stickers(self):
        fixtures = CLI.parent / 'regression-inputs'
        for name in ('meats mono universe has no 8.png', 'meats mono blessed are those 8.png',
                     'meats dots we are all running 8 3.png'):
            with self.subTest(sheet=name):
                source = self.root / name
                source.write_bytes((fixtures / name).read_bytes())
                original = source.read_bytes()
                self.cli('--copy', source)
                result = measure(source.with_stem(source.stem + '-clean'), 8)
                self.assertTrue(result['exact_count'], result)
                self.assertGreaterEqual(result['gap'], 5)
                self.assertEqual(source.read_bytes(), original)

    def test_strip_clears_attached_old_rim_traces_around_verified_artwork(self):
        name = 'meats dots we are all running 8 3.png'
        source = self.root / name
        source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
        self.cli('--make-transparent', '--copy', source)
        working = source.with_stem(source.stem + '-clean')
        with Image.open(working) as transparent:
            before = np.array(transparent)
        self.cli('--strip-rims', '--debug', working)
        with Image.open(working) as stripped:
            after = np.array(stripped)

        self.assertEqual(ndi.label(after[..., 3] > 0, np.ones((3, 3), dtype=bool))[1], 8)
        self.assertFalse(after[540:635, 389:397, 3].any())
        for y, x in ((81, 976), (373, 1075), (700, 803), (853, 1181)):
            self.assertGreater(before[y, x, 3], 0)
            self.assertEqual(after[y, x, 3], 0)
        for region in (np.s_[130:320, 1060:1250], np.s_[500:660, 500:743], np.s_[803:885, 490:1090]):
            np.testing.assert_array_equal(after[region], before[region])
        report = json.loads(working.with_stem(working.stem + '-report').with_suffix('.json').read_text())
        self.assertGreater(report['stages'][0]['details']['attached_rim_trace_pixels_removed'], 0)

    def test_default_spaces_and_rims_bare_sticker_sheets(self):
        cases = (
            ('cassie cache was inside 7.png', 7, True, ()),
            ('cassie instrument or 7.png', 6, True, [[3, 4]]),
            ('chilco architecture astronaut 8 has-bg.png', 8, False, ()),
        )
        fixtures = CLI.parent / 'regression-inputs'
        for name, expected, dark_outlines, joins in cases:
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((fixtures / name).read_bytes())
                run = self.cli('--copy', '--debug', source)
                self.assertNotIn('NOTE', run.stderr)
                self.geometry(source.with_stem(source.stem + '-clean'), expected)
                self.assertGreaterEqual(measure(source.with_stem(source.stem + '-clean'), expected)['gap'], 5)
                report = json.loads(source.with_stem(source.stem + '-report').with_suffix('.json').read_text())
                background, stripped, _, finish = (stage['details'] for stage in report['stages'])
                self.assertFalse(stripped['removed_white_borders'])
                self.assertTrue(finish['retained_artwork_rgba_preserved'])
                if dark_outlines:
                    self.assertIs(stripped['old_rims_present'], False)
                    self.assertEqual(stripped.get('dark_outline_splits', ()), joins)
                else:
                    self.assertNotEqual(background['background'], 'source_alpha')
                if joins:
                    self.assertIn('separated touching printed outlines (stickers 3 and 4)', run.stdout)

    def test_default_borders_bare_colored_and_cream_stickers(self):
        name = 'lsb compliance feature 8 2.png'
        source = self.root / name
        original = (CLI.parent / 'regression-inputs' / name).read_bytes()
        source.write_bytes(original)

        with Image.open(source) as image:
            transparent, _ = run_stage(image, 'make-transparent')
        bare, details = run_stage(transparent, 'strip-rims')
        self.assertIs(details['old_rims_present'], False)
        self.assertEqual(details['removed_white_borders'], [])
        before = np.asarray(transparent)
        labels, _ = ndi.label(before[..., 3] >= 96, np.ones((3, 3), bool))
        sizes = np.bincount(labels.ravel())
        artwork = (labels > 0) & (sizes[labels] > 10000)
        np.testing.assert_array_equal(np.asarray(bare)[artwork], before[artwork])
        self.assertEqual(ndi.label(np.asarray(bare)[..., 3] > 0, np.ones((3, 3), bool))[1], 8)

        run = self.cli('--copy', '--debug', source)
        self.assertNotIn('NOTE', run.stderr)
        output = source.with_stem(source.stem + '-clean')
        self.geometry(output, 8)
        self.assertGreaterEqual(measure(output, 8)['gap'], 5)
        report = json.loads(source.with_name(source.stem + '-report.json').read_text())
        self.assertIs(report['stages'][1]['details']['old_rims_present'], False)
        self.assertTrue(report['stages'][-1]['details']['retained_artwork_rgba_preserved'])
        self.assertEqual(source.read_bytes(), original)

    def test_strip_clears_old_rim_attached_by_matte_before_standalone_layout(self):
        name = 'cultish stare into latency 5.png'
        fixture = CLI.parent / 'regression-inputs' / name
        source = self.root / name
        source.write_bytes(fixture.read_bytes())
        with Image.open(source) as image:
            original = np.array(image)

        self.cli('--make-transparent', '--copy', source)
        working = source.with_stem(source.stem + '-clean')
        self.cli('--strip-rims', '--debug', working)
        with Image.open(working) as image:
            bare = np.array(image)
        for region in (np.s_[514:519, 1030:1240], np.s_[509:516, 1370:1500]):
            self.assertTrue(original[region][..., 3].any())
            self.assertFalse(bare[region].any())
        region = np.s_[620:850, 900:1550]
        np.testing.assert_array_equal(bare[region], original[region])
        # Measure along both tops of the printed rainbow. Looking only at
        # fixed transparent patches missed a second arc that still reached
        # over ten pixels past the ink before a new white rim was added.
        tops = (np.s_[505:550, 1040:1280], np.s_[505:555, 1360:1520])
        ink = (bare[..., 3] > 0) & (np.ptp(bare[..., :3], axis=2) >= 65)
        from_ink = ndi.distance_transform_cdt(~ink, metric='chessboard')
        for box in tops:
            self.assertFalse(np.any((bare[box][..., 3] > 0) & (from_ink[box] > 4)))
        self.assertEqual(ndi.label(bare[..., 3] > 0, np.ones((3, 3), bool))[1], 5)

        report = json.loads(working.with_stem(working.stem + '-report').with_suffix('.json').read_text())
        cleared = report['stages'][0]['details']['attached_rim_matte_pixels_by_sticker']
        self.assertEqual(set(cleared), {'5'})
        self.assertGreater(cleared['5'], 0)

        layout = self.cli('--layout', '--expects', 5, '--debug', working)
        self.assertNotIn('attached rim matte', layout.stdout)
        self.cli('--add-rims', '--expects', 5, working)
        with Image.open(working) as image:
            finished = np.asarray(image)
        self.assertEqual(finished.shape, bare.shape)
        for box in tops:
            self.assertFalse(np.any((finished[box][..., 3] > 0) & (from_ink[box] > 9)))
            columns = (ink[box]).any(axis=0)
            occupied = finished[box][..., 3] > 0
            first = occupied.argmax(axis=0)
            last = occupied.shape[0] - occupied[::-1].argmax(axis=0) - 1
            rows = np.arange(occupied.shape[0])[:, None]
            gaps = np.any(~occupied & (rows > first) & (rows < last), axis=0) & columns
            self.assertFalse(gaps.any())
        self.geometry(working, 5)
        self.assertGreaterEqual(measure(working, 5)['gap'], 5)
        self.assertEqual(source.read_bytes(), fixture.read_bytes())

    def test_cleanup_separates_stickers_linked_by_faint_colored_export_matte(self):
        image = np.zeros((200, 360, 4), dtype=np.uint8)
        image[30:170, 25:150] = (220, 45, 95, 255)
        image[30:170, 220:330] = (30, 125, 90, 255)
        image[99:101, 150:220] = (250, 30, 190, 23)
        image[40:130, 24] = (220, 45, 95, 65)
        image[80:115, 265:290] = (30, 125, 90, 24)

        result, details = run_stage(Image.fromarray(image), 'cleanup')
        after = np.asarray(result)
        self.assertEqual(ndi.label(after[..., 3] > 0, np.ones((3, 3), bool))[1], 2)
        self.assertFalse(after[99:101, 152:218].any())
        np.testing.assert_array_equal(after[30:170, 24:150], image[30:170, 24:150])
        np.testing.assert_array_equal(after[30:170, 220:330], image[30:170, 220:330])
        self.assertGreater(details['export_matte_pixels_removed'], 0)

    def test_folk_sheets_keep_eight_stickers_with_matte_or_detached_print(self):
        for name in ('folk either we do the work 8.png', 'folk every billionaire 8.png'):
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                self.cli('--copy', '--debug', source)
                output = source.with_stem(source.stem + '-clean')
                self.geometry(output, 8)
                self.assertGreaterEqual(measure(output, 8)['gap'], 5)
                report = json.loads(source.with_stem(source.stem + '-report').with_suffix('.json').read_text())
                stripped, layout, finish = (stage['details'] for stage in report['stages'][1:])
                self.assertEqual(layout['sticker_count'], 8)
                self.assertTrue(finish['retained_artwork_rgba_preserved'])
                with Image.open(output) as cleaned:
                    self.assertLess(cleaned.width, 1800)
                    after = np.array(cleaned)
                if name.startswith('folk either'):
                    self.assertEqual(stripped['bridged_fragments'], 3)
                    self.assertEqual(stripped['bridged_stickers'], [7])
                    dots = ((953, 827), (929, 843), (914, 852))
                    placement = next(item for item in layout['placements']
                                     if item['source_box'][0] < 953 < item['source_box'][2]
                                     and item['source_box'][1] < 827 < item['source_box'][3])
                    x0, y0, _, _ = placement['source_box']
                    x1, y1 = map(int, placement['artwork_origin'])
                    with Image.open(source) as original:
                        for x, y in dots:
                            np.testing.assert_array_equal(after[y + y1 - y0, x + x1 - x0],
                                                          original.getpixel((x, y)))
                else:
                    self.assertGreater(stripped['retry_join_pixels_removed'], 0)

    def test_folk_printed_slice_and_complex_rims_survive_layout(self):
        cases = (
            ('folk optimize equality 7.png', 7),
            ('folk r>g 7.png', 7),
            ('folk r>g suggestion 8.png', 8),
        )
        for name, count in cases:
            with self.subTest(name=name):
                source = self.root / name
                fixture = CLI.parent / 'regression-inputs' / name
                source.write_bytes(fixture.read_bytes())
                self.cli('--copy', '--debug', source)
                output = source.with_stem(source.stem + '-clean')
                stats = measure(output, count)
                self.assertTrue(stats['exact_count'], stats)
                self.assertTrue(stats['canvas_ok'], stats)
                self.assertGreaterEqual(stats['gap'], 5, stats)
                self.assertLess(stats['width'], 1900)
                report = json.loads(source.with_stem(source.stem + '-report').with_suffix('.json').read_text())
                stripped, layout, finish = (entry['details'] for entry in report['stages'][1:])
                self.assertTrue(finish['retained_artwork_rgba_preserved'])
                if name.startswith('folk optimize'):
                    x, y = 760, 238
                    item = next(item for item in layout['placements']
                                if item['source_box'][0] <= x < item['source_box'][2]
                                and item['source_box'][1] <= y < item['source_box'][3])
                    left, top, _, _ = item['source_box']
                    moved_x, moved_y = map(int, item['artwork_origin'])
                    with Image.open(source) as original, Image.open(output) as cleaned:
                        self.assertEqual(cleaned.getpixel((moved_x + x - left, moved_y + y - top)),
                                         original.getpixel((x, y)))
                if 'suggestion' in name:
                    self.assertIn('1', stripped['attached_rim_matte_pixels_by_sticker'])

    def test_folk_writing_and_strategy_finish_with_eight_stickers(self):
        for name in ('folk writing thinking 8.png', 'folk strategy 8.png'):
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                self.cli('--copy', '--debug', source)
                output = source.with_stem(source.stem + '-clean')
                self.geometry(output, 8, border=4)
                self.assertGreaterEqual(measure(output, 8)['gap'], 5)
                report_path = source.with_stem(source.stem + '-report').with_suffix('.json')
                finish = json.loads(report_path.read_text())['stages'][-1]['details']
                self.assertTrue(finish['retained_artwork_rgba_preserved'])
                if name.startswith('folk writing'):
                    self.assertEqual(finish['bridged_stickers'], [2, 7])

    def test_dixon_sheets_remove_external_scraps_and_finish_rims(self):
        cases = (
            ('dixon anti ai 8.png', 2, None),
            ('dixon anti-ai club 8.png', 2, None),
            ('dixon coerce upwards 8.png', None, 2),
            ('dixon nines dont matter 8.png', None, 3),
            ('dixon nines matter 8.png', None, 3),
        )
        for name, scraps, rough_rim in cases:
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                run = self.cli('--copy', '--debug', source)
                cleaned = source.with_stem(source.stem + '-clean')
                self.geometry(cleaned, 8)
                self.assertGreaterEqual(measure(cleaned, 8)['gap'], 5)
                report_path = source.with_stem(source.stem + '-report').with_suffix('.json')
                stages = json.loads(report_path.read_text())['stages']
                stripped, finish = stages[1]['details'], stages[-1]['details']
                self.assertTrue(finish['retained_artwork_rgba_preserved'])
                if scraps is not None:
                    self.assertEqual(stripped['detached_debris_components_removed'], scraps)
                    self.assertFalse(stripped.get('bridged_fragments'))
                    self.assertIn('removed 2 detached debris fragments near sticker 1', run.stdout)
                if rough_rim is not None:
                    actions = finish['border_actions']
                    action = actions[rough_rim - 1]
                    self.assertIn('rough rim edges or dents', action['reason'])

    def test_default_clears_tinted_rim_traces_before_validating_count(self):
        name = 'creation in the beginning 8.png'
        source = self.root / name
        source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
        run = self.cli('--copy', '--debug', source)
        self.assertIn('detached debris fragments near stickers 7 and 8', run.stdout)
        self.geometry(source.with_stem(source.stem + '-clean'), 8)
        report = json.loads(source.with_name(source.stem + '-report.json').read_text())
        stripped = report['stages'][1]['details']
        self.assertEqual(stripped['sticker_count'], 8)
        self.assertEqual(stripped['detached_debris_near_stickers'], [7, 8])
        self.assertGreaterEqual(stripped['detached_debris_components_removed'], 5)

    def test_grid_counts_artwork_bodies_instead_of_detached_rim_fragments(self):
        name = 'meats stripes free will 8 2.png'
        source = self.root / name
        original = (CLI.parent / 'regression-inputs' / name).read_bytes()
        source.write_bytes(original)
        self.cli('--copy', '--debug', '--grid', '4.4', source)
        output = source.with_stem(source.stem + '-clean')
        self.geometry(output, 8, border=4)
        self.assertGreaterEqual(measure(output, 8)['gap'], 5)
        report = json.loads(source.with_name(source.stem + '-report.json').read_text())
        stripped = next(stage['details'] for stage in report['stages'] if stage['stage'] == 'strip-rims')
        self.assertEqual(stripped['sticker_count'], 8)
        self.assertEqual(stripped['detached_rim_components_removed'], 6)
        self.assertEqual(source.read_bytes(), original)

    def test_strip_and_cut_mask_clear_dark_detached_debris(self):
        name = 'meats news free will 8.png'
        source = self.root / name
        source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
        self.cli('--make-transparent', '--copy', source)
        working = source.with_stem(source.stem + '-clean')
        before = working.read_bytes()

        preview = self.cli('--strip-rims', '--max-trim', 24, '--cut-mask', working)
        self.assertIn('removed 2 detached debris fragments near sticker 5', preview.stdout)
        self.assertEqual(working.read_bytes(), before)
        mask_path = working.with_stem(working.stem + '-cut-mask')
        with Image.open(mask_path) as mask:
            marked = np.array(mask)
        self.assertTrue((marked[793:795, 463:465] == 255).all())
        self.assertTrue((marked[807:809, 459:460] == 255).all())

        self.cli('--strip-rims', '--copy', working)
        stripped_path = working.with_stem(working.stem + '-clean')
        with Image.open(working) as prior, Image.open(stripped_path) as stripped:
            before_alpha = np.asarray(prior)[..., 3]
            after_alpha = np.asarray(stripped)[..., 3]
            np.testing.assert_array_equal(marked > 0, (before_alpha > 0) & (after_alpha == 0))
            self.assertEqual(ndi.label(after_alpha > 0, np.ones((3, 3)))[1], 8)

        cleanup_input = self.root / 'cleanup-only.png'
        cleanup_input.write_bytes(before)
        self.cli('--cleanup', '--copy', cleanup_input)
        with Image.open(cleanup_input.with_stem('cleanup-only-clean')) as cleaned:
            _, components = ndi.label(np.asarray(cleaned)[..., 3] > 0, np.ones((3, 3)))
            self.assertEqual(components, 3)  # The existing touching rims stay in place.

    def test_default_clears_rim_at_translucent_join_and_keeps_kettle_artwork(self):
        name = 'meats stripes universe staging 8.png'
        source = self.root / name
        original = (CLI.parent / 'regression-inputs' / name).read_bytes()
        source.write_bytes(original)
        self.cli('--copy', source)
        result = source.with_stem(source.stem + '-clean')
        self.geometry(result, 8)
        self.assertGreaterEqual(measure(result, 8)['gap'], 5)
        with Image.open(source) as before, Image.open(result) as after:
            artwork = np.asarray(before)
            finished = np.asarray(after)
        self.assertFalse(finished[29:41, 1448:1473, 3].any())
        self.assertFalse(finished[125:145, 1314:1325, 3].any())
        np.testing.assert_array_equal(finished[230:260, 1568:1584], artwork[230:260, 1568:1584])
        np.testing.assert_array_equal(finished[345:390, 1390:1480], artwork[345:390, 1390:1480])

    def test_default_reports_verified_white_bridge_splits_once(self):
        cases = (('meats oz rlhf alignment 9.png', 8, (570, 250), (800, 250)),
                 ('meats oz pretraining desitny 9.png', 9, (190, 825), (500, 825)))
        for name, expected, first, second in cases:
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                run = self.cli('--copy', '--debug', source)
                self.assertIn(f'found {expected} stickers, separated one set of touching rims (stickers', run.stdout)
                self.assertNotIn('split touching stickers through a verified white rim', run.stderr)
                output = source.with_stem(source.stem + '-clean')
                self.geometry(output, expected, border=4)
                self.assertGreaterEqual(measure(output, expected)['gap'], 5)
                report = json.loads(source.with_name(source.stem + '-report.json').read_text())
                details = report['stages'][1]['details']
                self.assertEqual(details['white_bridge_splits'], 1)
                self.assertEqual(details['separation_artwork_pixels'], 0)
                if expected == 8:
                    # A continuous ink stroke across the same white band
                    # must disable this fallback.
                    from silhouette import find_silhouettes

                    with Image.open(source) as original:
                        blocked = np.array(original.convert('RGBA'))
                    blocked[658:671, 246:252] = (0, 120, 75, 255)
                    seam = np.zeros(blocked.shape[:2], dtype=bool)
                    core, _, _ = find_silhouettes(blocked, bridge_mask=seam)
                    self.assertFalse(seam.any())
                    labels, _ = ndi.label(core, np.ones((3, 3)))
                    self.assertGreater(labels[first], 0)
                    self.assertEqual(labels[first], labels[second])

    def test_default_validates_all_sticker_bodies_after_white_rim_splits(self):
        cases = (
            ('meats oz fine tuned 8.png', 8, ('stickers 2 and 5',)),
            ('meats oz its accrual 7.png', 7, ('stickers 1 and 4',)),
            ('meats oz mttr retrospective 11.png', 11, ('stickers 2 and 3, stickers 3 and 4, stickers 4 and 8',)),
        )
        for name, expected, joins in cases:
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                run = self.cli('--copy', '--debug', source)
                self.assertIn(f'found {expected} stickers, separated', run.stdout)
                for join in joins:
                    self.assertIn(join, run.stdout)
                output = source.with_stem(source.stem + '-clean')
                self.geometry(output, expected, border=4)
                self.assertGreaterEqual(measure(output, expected)['gap'], 5)
                report = json.loads(source.with_name(source.stem + '-report.json').read_text())
                strip = report['stages'][1]['details']
                self.assertEqual(strip['sticker_count'], expected)
                self.assertEqual(strip['separation_artwork_pixels'], 0)
                if name == cases[0][0]:
                    self.assertGreater(strip['detached_rim_components_removed'], 0)
                    mismatch = self.cli('--copy', '--expects', 7, source, ok=False)
                    self.assertNotEqual(mismatch.returncode, 0)
                    self.assertIn('Expected 7 separate stickers, found 8.', mismatch.stderr)
                    self.assertIn('Verified rim cuts involved stickers 2 and 5.', mismatch.stderr)
                if expected == 11:
                    self.assertGreater(strip['white_join_tab_pixels_removed'], 0)
                    self.assertGreater(strip['rims_removed_after_separation']['2'], 10_000)
                    with Image.open(output) as finished:
                        default = np.array(finished)
                    self.assertFalse(default[316:325, 1186:1191, 3].any())
                    output.unlink()
                    self.cli('--expects', 11, '--copy', source)
                    with Image.open(output) as finished:
                        np.testing.assert_array_equal(np.asarray(finished), default)

    def test_default_clears_panel_overhang_and_rough_white_rims(self):
        cases = (
            ('meats oz prefill first 7.png', 7, ((560, 1167), (650, 1167)),
             np.s_[560:700, 1148:1160]),
            ('meats oz prompting continue 9.png', 8, ((405, 100), (654, 1500), (899, 650)),
             np.s_[711:790, 1460:1580]),
        )
        for name, expected, exterior, artwork in cases:
            with self.subTest(name=name):
                source = self.root / name
                source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
                self.cli('--copy', source)
                result = source.with_stem(source.stem + '-clean')
                self.geometry(result, expected)
                self.assertGreaterEqual(measure(result, expected)['gap'], 5)
                with Image.open(result) as output, Image.open(source) as original:
                    pixels = np.asarray(output)
                    for y, x in exterior:
                        self.assertEqual(pixels[y, x, 3], 0)
                    np.testing.assert_array_equal(pixels[artwork], np.asarray(original)[artwork])

    def test_reported_mono_sheets_clear_rim_scraps_and_preserve_print(self):
        fixtures = CLI.parent / 'regression-inputs'
        cases = (
            ('meats mono its accrual 7.png',
             (np.s_[120:300, 38:42], np.s_[79:83, 120:270]), np.s_[120:320, 110:330]),
            ('meats mono operational 6.png',
             (np.s_[625:750, 42:45], np.s_[525:532, 356:399]), np.s_[620:765, 100:300]),
        )
        for name, rim_regions, printed_region in cases:
            with self.subTest(sheet=name):
                source = self.root / name
                source.write_bytes((fixtures / name).read_bytes())
                self.cli('--strip', '--copy', '--expects', 7, source)
                with Image.open(source) as original, Image.open(source.with_stem(source.stem + '-clean')) as stripped:
                    pixels = np.asarray(original.convert('RGBA'))
                    result = np.asarray(stripped.convert('RGBA'))
                for region in rim_regions:
                    self.assertTrue(pixels[region][..., 3].any())
                    self.assertFalse(result[region][..., 3].any())
                np.testing.assert_array_equal(result[printed_region], pixels[printed_region])
                self.assertEqual(ndi.label(result[..., 3] > 0, np.ones((3, 3)))[1], 7)

    def test_strip_removes_matte_when_the_visible_sticker_count_already_matches(self):
        sheet = np.zeros((300, 490, 4), dtype=np.uint8)
        sheet[12:270, 13:214] = (234, 233, 234, 3)
        sheet[40:245, 40:195] = (16, 86, 143, 255)
        sheet[44:245, 282:450] = (200, 24, 108, 255)
        sheet[65:115, 14:19] = (230, 230, 230, 214)
        sheet[155:198, 15:23] = (219, 219, 219, 213)
        stripped, details = run_stage(Image.fromarray(sheet), 'strip-rims', expects=2)
        self.assertGreater(details['retry_join_pixels_removed'], 0)
        result = np.asarray(stripped)
        self.assertFalse(result[12:270, 13:24, 3].any())
        np.testing.assert_array_equal(result[40:245, 40:195], sheet[40:245, 40:195])
        _, layout = run_stage(stripped, 'layout', expects=2)
        self.assertEqual(layout['sticker_count'], 2)

    def test_plan_shows_detected_source_stickers_if_layout_is_blocked(self):
        source = self.root / 'blocked-plan.png'
        self.draw_sheet(source)
        original = source.read_bytes()
        stdout = io.StringIO()
        from sheet_cleanup import StageValidationError, cli

        with redirect_stdout(stdout), patch('sheet_cleanup.execute_pipeline',
                                            side_effect=StageValidationError('Layout needs review')):
            self.assertEqual(cli(['--plan', str(source)]), 0)
        self.assertIn('Predicted output unavailable: Layout needs review', stdout.getvalue())
        self.assertIn('Sticker layout', stdout.getvalue())
        self.assertEqual(source.read_bytes(), original)

    def test_strip_verification_retries_a_measurable_leftover_rim(self):
        rgba = np.zeros((142, 234, 4), dtype=np.uint8)
        rgba[10:132, 10:224] = (239, 239, 239, 253)
        rgba[19:123, 19:215] = (11, 90, 174, 253)
        rgba[19:123, 83:142] = (248, 242, 233, 253)
        artwork = np.zeros_like(rgba)
        artwork[19:123, 19:215] = rgba[19:123, 19:215]
        output, details = verify_stripped_artwork(rgba, 24, lambda message: None)
        self.assertTrue(details['strip_verified'])
        self.assertGreater(details['residual_rim_pixels_removed'], 0)
        np.testing.assert_array_equal(output, artwork)
        np.testing.assert_array_equal(verify_stripped_artwork(output, 24, lambda message: None)[0], artwork)

    def test_planned_cleanup_retries_touching_rims_and_stops_if_retry_fails(self):
        artwork = np.zeros((140, 245, 4), dtype=np.uint8)
        artwork[24:110, 12:102] = (11, 90, 174, 255)
        artwork[24:110, 112:232] = (170, 12, 49, 255)
        bare = Image.fromarray(artwork)
        joined = artwork.copy()
        joined[52, 102:112] = (255, 255, 255, 1)
        broken_finish = Image.fromarray(joined)
        original_stage = run_stage
        for repairable in (True, False):
            calls = []
            def stage(image, step, *args, **kwargs):
                calls.append(step)
                if step == 'add-rims' and (calls.count(step) == 1 or not repairable):
                    return broken_finish, {}
                return original_stage(image, step, *args, **kwargs)
            with patch('sheet_cleanup.run_stage', side_effect=stage):
                if repairable:
                    _, stages = run_planned_cleanup(bare, 5, 5, 0, None, lambda _: None, expects=2)
                    self.assertTrue(all(row['details']['stage_verified'] for row in stages))
                else:
                    with self.assertRaisesRegex(ValueError, 'Rim finish: Expected 2 separate stickers, found 1'):
                        run_planned_cleanup(bare, 5, 5, 0, None, lambda _: None, expects=2)
            self.assertEqual(calls.count('layout'), 2)
            self.assertEqual(calls.count('add-rims'), 2)

    def test_rim_verification_detects_a_spike_and_redraws_without_changing_artwork(self):
        artwork = np.zeros((140, 245), dtype=bool)
        artwork[30:110, 36:209] = True
        rgba = np.zeros((*artwork.shape, 4), dtype=np.uint8)
        rgba[ndi.binary_dilation(artwork, np.ones((3, 3)), iterations=5)] = 255
        rgba[19:25, 112:114] = 255
        rgba[artwork] = (11, 90, 174, 255)
        self.assertEqual(rim_surface_defects(rgba, artwork, 5), 'spikes in the rim')
        result, details = arrange(rgba, artwork, border=5, gap=5, reuse_borders=True)
        self.assertIn('spikes in the rim', details['border_actions'][0]['reason'])
        self.assertTrue(details['retained_artwork_rgba_preserved'])
        self.assertEqual(ndi.label(result[..., 3] > 0, np.ones((3, 3)))[1], 1)

    def test_add_rims_rounds_a_local_notch_without_changing_the_tag(self):
        name = 'meats news rlhf alignment 8.png'
        source = self.root / name
        source.write_bytes((CLI.parent / 'regression-inputs' / name).read_bytes())
        self.cli('--make-transparent', '--copy', source)
        working = source.with_stem(source.stem + '-clean')
        self.cli('--strip-rims', working)
        self.cli('--layout', '--border', 5, '--gap', 5, working)
        with Image.open(working) as image:
            artwork = np.array(image)

        self.cli('--add-rims', '--border', 5, '--gap', 5, '--border-strategy', 'radiate', '--debug', working)
        self.geometry(working, 8)
        with Image.open(working) as image:
            finished = np.asarray(image)
        occupied = artwork[..., 3] > 0
        np.testing.assert_array_equal(finished[occupied], artwork[occupied])
        limits = ndi.binary_dilation(occupied, np.ones((3, 3), dtype=bool), iterations=5)
        self.assertFalse(finished[..., 3][~limits].any())
        report = json.loads(working.with_name(working.stem + '-report.json').read_text())
        details = report['stages'][-1]['details']
        tag, = (action for action in details['border_actions']
                if details['sticker_numbers'][str(action['source_label'])] == 7)
        self.assertEqual(tag['reason'], 'rounded a rough section of the new rim')

    def test_shared_rim_strip_discards_the_tinted_spine_with_its_faint_matte(self):
        sheet = np.zeros((240, 320, 4), dtype=np.uint8)
        sheet[50:210, 40:280] = (68, 120, 40, 255)
        sheet[40:44, 120:190] = (22, 57, 23, 5)
        sheet[44, 120:190] = (68, 108, 64, 145)
        detected = detached_contour_fringe(sheet, 24, after_shared_rim=True)
        expected = np.zeros(sheet.shape[:2], dtype=bool)
        expected[40:45, 120:190] = True
        np.testing.assert_array_equal(detected, expected)
        self.assertFalse(detached_contour_fringe(sheet, 24).any())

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

        self.cli('--polish', '--copy', source)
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
        self.assertGreater(details['shared_white_rim_pixels'], 0)
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertTrue(details['retained_artwork_rgba_preserved'])

        image.info['stixcut-cleanup'] = cleanup_stamp(image, 5, 5, 24, None, None, version=3)
        repaired, audit = execute_pipeline(image, ['all'], 5, 5, 24, None, lambda _: None)
        self.assertFalse(audit.get('unchanged', False))
        self.assertEqual(audit['stages'][-1]['details']['separated_components'], 8)
        with Image.open(source.with_name('joined-pair-clean.png')) as clean:
            np.testing.assert_array_equal(np.asarray(repaired), np.asarray(clean))

    def test_translucent_rim_cut_requires_pale_pixels_near_firm_opacity(self):
        rgba = np.zeros((240, 420, 4), dtype=np.uint8)
        for start in (20, 193):
            rgba[40:200, start:start + 170] = (253, 253, 253, 255)
            rgba[46:194, start + 6:start + 164] = (20, 80, 160, 255)
        rgba[106:133, 190:193] = (221, 218, 223, 217)
        mask = rgba[..., 3] > 0
        pieces, seam = split_translucent_rim_join(rgba, mask, 1, mask.sum())
        self.assertEqual(ndi.label(pieces, np.ones((3, 3), dtype=bool))[1], 2)
        self.assertTrue(np.all(rgba[seam, 3] == 217))

        rgba[106:133, 190:193, :3] = (180, 26, 78)
        self.assertIsNone(split_translucent_rim_join(rgba, mask, 1, mask.sum()))

    def test_separate_shallow_fringe_does_not_veto_a_verified_rim_cut(self):
        rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
        rgba[12:33, 10:16, :3] = 32
        rgba[50, 50] = (215, 215, 215, 100)
        seam = np.zeros((64, 64), dtype=bool)
        seam[15:30, 20] = True
        seam[50, 50] = True
        distance = np.ones(seam.shape)
        distance[15:30, 20] = 6

        self.assertFalse(unverified_deep_cut(rgba, seam, distance))
        rgba[15:22, 20, :3] = (160, 15, 32)
        self.assertTrue(unverified_deep_cut(rgba, seam, distance))

    def test_strip_follows_a_cream_face_under_a_layered_white_rim(self):
        source = self.root / 'cream-face.png'
        sheet = Image.new('RGBA', (420, 340))
        draw = ImageDraw.Draw(sheet)
        draw.rounded_rectangle((24, 24, 385, 312), 32, fill='white')
        draw.rounded_rectangle((30, 30, 377, 307), 22, fill=(253, 253, 253, 253))
        draw.rounded_rectangle((42, 42, 365, 300), 15, fill=(226, 223, 220, 253))
        paper = (248, 244, 238, 253)
        draw.rounded_rectangle((43, 43, 364, 299), 14, fill=paper)
        draw.rounded_rectangle((43, 245, 364, 300), 14, fill=(221, 15, 42, 253))
        draw.rectangle((43, 245, 364, 274), fill=(221, 15, 42, 253))
        draw.rectangle((61, 102, 84, 152), fill=(30, 30, 30, 253))
        draw.rectangle((18, 116, 24, 175), fill='white')
        sheet.save(source)
        self.cli('--strip-rims', '--expects', 1, '--copy', source)
        with Image.open(source.with_name('cream-face-clean.png')) as stripped:
            output = np.asarray(stripped)
        original = np.asarray(sheet)
        x, y, right, bottom = sheet.getchannel('A').getbbox()
        tile = original[y:bottom, x:right]
        foreground = tile[..., 3] > 0
        contour = strip_rim_from_cream_panel(tile, foreground, 24)
        self.assertIsNot(contour, foreground)
        self.assertFalse(contour[:41 - y, 78 - x:343 - x].any())
        self.assertFalse(contour[55 - y:230 - y, :41 - x].any())
        printed = (np.ptp(original[..., :3], axis=2) >= 60) | ((original[..., :3].max(axis=2) <= 165) &
                                                              (original[..., 3] > 0))
        np.testing.assert_array_equal(output[printed], original[printed])
        np.testing.assert_array_equal(output[55:240, 52:358], original[55:240, 52:358])
        self.assertFalse(output[24:41, 78:343, 3].any())
        self.assertFalse(output[55:230, :41, 3].any())
        self.assertEqual(ndi.label(output[..., 3] > 0, np.ones((3, 3)))[1], 1)

    def test_debug_success_lines_show_the_keyline_method_by_sticker(self):
        image = Image.new('RGBA', (476, 272))
        draw = ImageDraw.Draw(image)
        for left in (40, 250):
            draw.rounded_rectangle((left, 50, left + 175, 220), radius=15, fill='white')
            draw.rounded_rectangle((left + 8, 58, left + 167, 212), radius=7, fill='#191919')
            draw.rounded_rectangle((left + 12, 62, left + 163, 208), radius=3, fill='#f5ebe0')
        source = self.root / 'keyline-methods.png'
        image.save(source)
        result = self.cli('--strip-rims', '--debug', '--expects', 2, '--copy', source)
        self.assertIn('OK keyline-methods.png — 1 printed keyline; 2 printed keyline', result.stdout)
        with Image.open(source.with_name('keyline-methods-clean.png')) as stripped:
            output = np.asarray(stripped)
        self.assertEqual(tuple(output[58, 100]), (25, 25, 25, 255))
        self.assertEqual(output[57, 100, 3], 0)

    def test_verified_white_join_can_abut_printed_artwork(self):
        rgba = np.full((70, 80, 4), 255, dtype=np.uint8)
        rgba[15:55, 20:40, :3] = (22, 22, 22)
        seam = np.zeros(rgba.shape[:2], dtype=bool)
        seam[20:50, 40] = True
        distance = np.full(seam.shape, 8)
        self.assertEqual(separation_details(rgba, seam, distance)['separation_rim_only_pixels'], 0)
        detected = separation_details(rgba, seam, distance, pale_join=True)
        self.assertEqual(detected['separation_rim_only_pixels'], int(seam.sum()))
        rgba[30, 40, :3] = (22, 22, 22)
        detected = separation_details(rgba, seam, distance, pale_join=True)
        self.assertEqual(detected['separation_artwork_pixels'], 1)
        self.assertEqual(detected['separation_rim_only_pixels'], 0)

    def test_strip_rims_clears_translucent_pixels_bypassing_a_verified_cut(self):
        sheet = np.zeros((350, 470, 4), dtype=np.uint8)
        sheet[32:170, 24:250] = (29, 93, 153, 255)
        sheet[180:320, 210:447] = (217, 132, 32, 255)
        sheet[166:170, 227:237] = (250, 249, 244, 255)
        sheet[180:185, 220:232] = (250, 249, 244, 255)
        sheet[170:176, 229, :3] = (248, 229, 235)
        sheet[170:176, 229, 3] = (176, 166, 159, 146, 134, 150)
        sheet[176:180, 228, :3] = (251, 243, 247)
        sheet[176:180, 228, 3] = (248, 230, 206, 179)
        sheet[176:180, 229, :3] = (244, 222, 233)
        sheet[176:180, 229, 3] = (95, 69, 48, 30)
        sheet[174:176, 230, 3] = (2, 1)
        sheet[170:180, 244] = (230, 230, 230, 80)
        neighbors = np.ones((3, 3), dtype=bool)
        self.assertEqual(ndi.label(sheet[..., 3] > 0, neighbors)[1], 1)

        source = self.root / 'diagonal-fringe.png'
        Image.fromarray(sheet).save(source)
        self.cli('--strip-rims', '--expects', 2, '--copy', '--debug', source)
        with Image.open(source.with_name('diagonal-fringe-clean.png')) as stripped:
            output = np.asarray(stripped)
        self.assertEqual(ndi.label(output[..., 3] > 0, neighbors)[1], 2)
        self.assertFalse(output[174:176, 230, 3].all())
        self.assertFalse(output[170:180, 244, 3].all())
        np.testing.assert_array_equal(output[40:160, 40:230], sheet[40:160, 40:230])
        details = json.loads(source.with_name('diagonal-fringe-report.json').read_text())['stages'][-1]['details']
        self.assertEqual(details['separation_seam_pixels'], 1)
        self.assertGreaterEqual(details['separation_fringe_pixels'], 2)

    def test_expected_count_blocks_writes_and_checks_already_cleaned_output(self):
        source = self.root / 'count-check.png'
        self.draw_sheet(source)
        original = source.read_bytes()
        for flags in ((), ('--copy',)):
            result = self.cli('--expects', 4, *flags, source, ok=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Expected 4 separate stickers, found 3', result.stderr)
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(source.with_name('count-check-clean.png').exists())
            self.assertFalse((self.root / '.originals').exists())

        self.cli('--expects', 3, '--copy', '--debug', source)
        details = json.loads(source.with_name('count-check-report.json').read_text())['stages'][-1]['details']
        self.assertEqual(details['expected_sticker_count'], 3)
        cleaned = source.with_name('count-check-clean.png')
        result = self.cli('--expects', 4, cleaned, ok=False)
        self.assertIn('Expected 4 separate stickers, found 3', result.stderr)
        self.assertIn('unchanged', self.cli('--expects', 3, cleaned).stdout)

    def test_split_artwork_cut_can_target_a_pair_or_the_whole_sheet(self):
        source = self.root / 'joined.png'
        image = Image.new('RGBA', (460, 310))
        draw = ImageDraw.Draw(image)
        for y in (20, 154):
            for x in (20, 250):
                draw.rectangle((x, y, x + 189, y + 133), fill='#206772')
        image.save(source)
        original = source.read_bytes()
        flags = ('--split', '--grid', '2x2')
        pair = (*flags, '--between', '1,3')
        denied = self.cli(*pair, '--copy', source, ok=False)
        self.assertIn('artwork pixels near stickers 1 and 3', denied.stderr)
        self.assertEqual(source.read_bytes(), original)

        approved = (*pair, '--force')
        plan = self.cli(*approved, '--plan', source).stdout
        self.assertIn('--between 1,3 --force', plan)
        self.cli(*pair, '--allow-artwork-cut', '--cut-mask', source)
        run = self.cli(*approved, '--copy', source)
        self.assertIn('artwork pixels near stickers 1 and 3', run.stderr)
        with Image.open(source.with_stem('joined-clean')) as edited:
            result = np.array(edited)
        before = np.asarray(image)
        np.testing.assert_array_equal(result[:, 230:], before[:, 230:])
        removed = (before[..., 3] > 0) & (result[..., 3] == 0)
        self.assertTrue(removed[150:158, 40:200].any())
        with Image.open(source.with_stem('joined-cut-mask')) as preview:
            np.testing.assert_array_equal(np.array(preview) > 0, removed)
        self.assertEqual(source.read_bytes(), original)

        denied_whole = self.cli(*flags, source, ok=False)
        self.assertIn('--force', denied_whole.stderr)
        run = self.cli(*flags, '--force', '--expects', 4, source)
        self.assertIn('artwork pixels near stickers 1, 2, 3 and 4', run.stderr)
        stats = measure(source, 4)
        self.assertTrue(stats['exact_count'], stats)
        self.assertGreaterEqual(stats['gap'], 5)

    def test_grid_accepts_rows_first_and_different_counts_per_row(self):
        for layout, rows in (('3x2', (2, 2, 2)), ('3.4.3', (3, 4, 3))):
            with self.subTest(layout=layout):
                source = self.root / f'grid-{layout}.png'
                image = Image.new('RGBA', (840, 480))
                draw = ImageDraw.Draw(image)
                centers = []
                for row, columns in enumerate(rows):
                    y = (row * 2 + 1) * 80
                    for col in range(columns):
                        x = round((col + .5) * 840 / columns)
                        centers.append((y, x))
                        draw.rectangle((x - 48, y - 41, x + 48, y + 41), fill='#206772')
                image.save(source)
                guides = np.zeros((480, 840), dtype=np.uint8)
                for y, x in centers:
                    guides[y, x] = 25
                ys, xs = np.nonzero(grid_markers(guides, rows))
                self.assertEqual(list(zip(ys, xs)), centers)
                self.cli('--grid', layout, '--expects', sum(rows), '--copy', '--debug', source)
                self.geometry(source.with_name(f'{source.stem}-clean.png'), sum(rows), border=4)
                report = json.loads(source.with_name(f'{source.stem}-report.json').read_text())
                self.assertEqual(report['stages'][-1]['details']['grid_rows'], list(rows))
                result = self.cli('--split', '--grid', layout, '--expects', sum(rows), '--plan', source)
                self.assertIn(f'--grid {layout} --expects {sum(rows)}', result.stdout)
                self.cli('--split', '--grid', layout, '--expects', sum(rows), source)

        error = self.cli('--grid', '3.4.3', '--expects', 9, '--plan', ok=False)
        self.assertIn('--grid specifies 10 stickers but --expects is 9', error.stderr)

        guides = np.zeros((360, 480), dtype=np.uint8)
        guides[60, 120] = guides[60, 360] = 80
        guides[135, 240] = 90  # Tall sticker from the row above.
        guides[185, 240] = 80
        guides[300, 240] = 80
        self.assertEqual(grid_markers(guides, (2, 1, 1))[185, 240], 3)

    def test_grid_keeps_two_panels_of_one_sticker_together_at_an_outer_join(self):
        image = Image.new('RGBA', (840, 480))
        draw = ImageDraw.Draw(image)
        for y in (30, 244):
            for x in (24, 304, 584):
                draw.rounded_rectangle((x, y, x + 232, y + 202), radius=18, fill='white')
                draw.rounded_rectangle((x + 7, y + 7, x + 225, y + 195), radius=11, fill='#206772')
        draw.rectangle((682, 232, 718, 244), fill='white')
        draw.rectangle((684, 251, 717, 439), fill='#f7f6f4')
        draw.rectangle((719, 270, 795, 421), fill='#c51365')

        core, details, _ = find_silhouettes(np.asarray(image), (3, 3))
        labels, count = ndi.label(core, np.ones((3, 3), dtype=bool))
        self.assertEqual(count, 6)
        self.assertEqual(labels[350, 640], labels[350, 766])
        self.assertNotEqual(labels[150, 703], labels[350, 766])
        self.assertEqual(details['separation_artwork_pixels'], 0)

    def test_full_cleanup_reports_the_number_of_touching_rim_sets_without_verbose(self):
        source = self.root / 'multiple-pale-joins.png'
        image = Image.new('RGBA', (896, 512))
        draw = ImageDraw.Draw(image)
        for y, positions in ((45, (45, 223, 465, 643)), (270, (45, 250, 465, 670))):
            for x in positions:
                draw.rounded_rectangle((x, y, x + 175, y + 165), radius=12, fill='white')
                draw.rounded_rectangle((x + 5, y + 5, x + 170, y + 160), radius=7, fill='#206772')
                draw.rectangle((x + 11, y + 5, x + 90, y + 125), fill='#f8f5ef')
        draw.rectangle((220, 110, 223, 141), fill=(255, 255, 255, 160))
        single = source.with_name('one-rim-join.png')
        image.save(single)
        result = self.cli('--copy', '--expects', 8, single)
        self.assertIn('found 8 stickers, separated one set of touching rims (stickers 1 and 2)', result.stdout)
        self.assertNotIn('Check the sticker count and artwork', result.stderr)

        draw.rectangle((640, 110, 643, 141), fill=(255, 255, 255, 160))
        image.save(source)

        result = self.cli('--copy', '--debug', source)
        info = 'found 8 stickers, separated 2 sets of touching rims'
        self.assertIn(info + ' (stickers 1 and 2, stickers 3 and 4)', result.stdout)
        self.assertNotIn('Check the sticker count and artwork', result.stderr)
        output = source.with_name('multiple-pale-joins-clean.png')
        self.geometry(output, 8, border=4)
        report = json.loads(source.with_name('multiple-pale-joins-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertTrue(details['retained_artwork_rgba_preserved'])
        repeated = self.cli(output)
        self.assertIn('unchanged', repeated.stdout)
        self.assertNotIn(info, repeated.stdout)

        mixed = source.with_name('translucent-and-opaque-joins.png')
        draw.rectangle((640, 110, 643, 141), fill='white')
        image.save(mixed)
        result = self.cli('--copy', '--debug', '--expects', 8, mixed)
        self.assertIn(info, result.stdout)
        self.geometry(mixed.with_name('translucent-and-opaque-joins-clean.png'), 8, border=4)
        report = json.loads(mixed.with_name('translucent-and-opaque-joins-report.json').read_text())
        details = report['stages'][-1]['details']
        self.assertEqual(details['separation_rim_only_pixels'], details['separation_seam_pixels'])

        for x in (220, 640):
            draw.rectangle((x, 110, x + 3, 141), fill=(224, 230, 227, 240))
        _, details, _ = find_silhouettes(np.asarray(image))
        self.assertEqual(details['sticker_count'], 8)
        self.assertEqual(details['separation_rim_only_pixels'], details['separation_seam_pixels'])
        self.assertTrue(details['separation_needs_review'])

        for x in (220, 640):
            draw.rectangle((x, 110, x + 3, 141), fill='white')
            draw.line((x, 110, x + 3, 110), fill=(212, 178, 186, 97))
        _, details, _ = find_silhouettes(np.asarray(image))
        self.assertEqual(details['sticker_count'], 8)
        self.assertEqual(details['separation_artwork_pixels'], 0)
        self.assertTrue(details['separation_needs_review'])

        blocked = source.with_name('multiple-uncertain-joins.png')
        for x in (220, 640):
            draw.rectangle((x, 110, x + 3, 141), fill='#5a5a5a')
        image.save(blocked)
        result = self.cli('--copy', '--debug', blocked, ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('8 apparent designs in 6 connected shapes', result.stderr)
        self.assertFalse(blocked.with_name('multiple-uncertain-joins-clean.png').exists())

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
        self.assertIn('removed 1 detached debris fragment near sticker 1', result.stdout)
        self.assertTrue(result.stdout.endswith('OK detached.png\n'))
        self.assertEqual(result.stderr, '')
        output = self.root / 'detached-clean.png'
        self.geometry(output, 3)
        data = np.asarray(Image.open(output).convert('RGBA'))
        self.assertEqual(np.count_nonzero(np.all(data == dot, axis=-1)), 64)
        self.assertFalse(np.all(data == scrap, axis=-1).any())


if __name__ == '__main__':
    unittest.main()
