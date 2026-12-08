"""Inspect and smooth the exterior of individual white die-cut borders."""
import numpy as np
from scipy import ndimage as ndi

NEIGHBORS = np.ones((3, 3), dtype=bool)


def antialiased_coverage(silhouette):
    coverage = ndi.gaussian_filter(silhouette.astype(np.float32), 1.15, mode='constant')
    alpha = np.rint(255 * np.clip((coverage - .34) / .32, 0, 1)).astype(np.uint8)
    # Preserve the same contour at the 50% coverage threshold on another pass.
    return np.where(silhouette, np.maximum(alpha, 128), np.minimum(alpha, 127))


def rim_pinholes(alpha, protected):
    holes = ndi.binary_fill_holes(alpha > 0, NEIGHBORS) & (alpha == 0) & ~protected
    labels, _ = ndi.label(holes, NEIGHBORS)
    return holes & (np.bincount(labels.ravel())[labels] <= 9)


def new_rim_pinholes(tile, source_alpha, artwork, width):
    """Find the small holes and narrow slits created by a rebuilt rim."""
    opaque = tile[..., 3] >= 128
    holes = ndi.binary_fill_holes(opaque, NEIGHBORS) & ~opaque
    labels, count = ndi.label(holes, NEIGHBORS)
    protected = np.bincount(labels[holes & artwork], minlength=count + 1)
    source_opaque = source_alpha >= 128
    original_holes = ndi.binary_fill_holes(source_opaque, NEIGHBORS) & ~source_opaque
    overlaps_hole = np.bincount(labels[holes & original_holes], minlength=count + 1)
    outside_source = np.bincount(labels[holes & ~source_opaque], minlength=count + 1)
    sizes = np.bincount(labels.ravel())
    narrow = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(ndi.find_objects(labels), 1):
        narrow[index] = min(side.stop - side.start for side in box) == 1
    fill = ((protected == 0) & (overlaps_hole == 0) &
            (((outside_source == 0) & (sizes <= (2 * width) ** 2)) |
             (narrow & (sizes <= 2 * width))))
    return holes & fill[labels]


def smooth_edge(tile, artwork, *, force=False):
    """Antialias a short-scale contour while retaining the artwork and interior holes."""
    alpha = tile[..., 3]
    silhouette = ndi.binary_fill_holes(alpha >= 128, NEIGHBORS)
    if not silhouette.any():
        return tile, 0
    edge = ndi.binary_dilation(silhouette, NEIGHBORS, iterations=2)
    edge &= ~ndi.binary_erosion(silhouette, NEIGHBORS, iterations=2)
    protected = ndi.binary_fill_holes(artwork, NEIGHBORS)
    exterior = edge & ~protected
    pinholes = rim_pinholes(alpha, protected)
    if not force and not pinholes.any():
        canonical = antialiased_coverage(silhouette)
        if np.array_equal(alpha[exterior], canonical[exterior]):
            return tile, 0
    coverage = ndi.gaussian_filter(silhouette.astype(np.float32), 1.6, mode='constant')
    smooth_shape = np.where(exterior, coverage >= .5, silhouette)
    smoothed = antialiased_coverage(smooth_shape)
    changed = exterior & (smoothed != alpha)
    if not changed.any() and not pinholes.any():
        return tile, 0
    if not force:
        # Ignore isolated corner pixels and small differences in rasterization.
        rough = changed & (np.abs(smoothed.astype(np.int16) - alpha) >= 48)
        if rough.sum() < max(8, round(.018 * exterior.sum())):
            changed[:] = False
            if not pinholes.any():
                return tile, 0
    polished = tile.copy()
    polished[changed] = 255
    polished[..., 3][changed] = smoothed[changed]
    polished[changed & (smoothed == 0)] = 0
    if changed.any():
        pinholes |= rim_pinholes(polished[..., 3], protected)
    polished[pinholes] = 255
    if ndi.label(polished[..., 3] > 0, NEIGHBORS)[1] != 1:
        return tile, 0
    return polished, int(np.count_nonzero(changed | pinholes))


def has_finished_rim(tile, width):
    """Verify an already-antialiased rim from the outside when the core is ambiguous."""
    alpha = tile[..., 3]
    rgb = tile[..., :3]
    outline = ndi.binary_fill_holes(alpha >= 128, NEIGHBORS)
    depth = ndi.distance_transform_cdt(outline, metric='chessboard')
    edge = (alpha > 0) & (depth <= 1)
    if not edge.any() or not np.array_equal(alpha[edge], antialiased_coverage(outline)[edge]):
        return False
    white = np.all(rgb == 255, axis=2)
    shell = (alpha > 0) & (depth <= max(1, width - 1))
    if not white[shell].all():
        return False
    artwork = (alpha >= 128) & ~white
    if not artwork.any():
        return False
    thickness = ndi.distance_transform_cdt(~artwork, metric='chessboard')[depth == 1]
    return bool(len(thickness) and max(1, width - 1) <= np.median(thickness) <= width + 1)


def rim_widths(alpha, envelope):
    outer = ndi.binary_fill_holes(alpha >= 128, NEIGHBORS)
    contour = outer & ~ndi.binary_erosion(outer, NEIGHBORS)
    return ndi.distance_transform_cdt(~envelope, metric='chessboard')[contour]


def redraw_existing_contour(tile, artwork, width):
    """Replace a mostly white rim while preserving its narrow cut contour."""
    alpha = tile[..., 3]
    envelope = ndi.binary_fill_holes(artwork, NEIGHBORS)
    rim = (alpha > 0) & ~envelope
    substantial = rim & (alpha >= 192)
    if not substantial.any():
        return None
    colors = tile[..., :3][substantial]
    low, chroma = colors.min(axis=1), np.ptp(colors, axis=1)
    white = (low >= 240) & (chroma <= 9)
    pale = (low >= 220) & (chroma <= 22)
    if white.mean() < .75 or pale.mean() < .94:
        return None
    distances = rim_widths(alpha, envelope)
    if (not len(distances) or not max(2, width - 2) <= np.median(distances) <= width + 1
            or np.percentile(distances, 95) > width + 2):
        return None
    redraw = tile.copy()
    redraw[..., :3][rim] = 255
    polished, changed = smooth_edge(redraw, artwork)
    if ndi.label(polished[..., 3] > 0, NEIGHBORS)[1] == 1:
        return polished, changed
    return None


def inspect_border(tile, artwork, width):
    """Return the action for an isolated sticker and its confidently identified core."""
    alpha = tile[..., 3]
    visible = alpha > 0
    envelope = ndi.binary_fill_holes(artwork, NEIGHBORS)
    rim = visible & ~envelope
    if not rim.any():
        return 'redraw', 'white border missing or unclear'
    rgb = tile[..., :3]
    white = (rgb.min(axis=2) >= 240) & (np.ptp(rgb, axis=2) <= 9)
    if (rim & ~white).any():
        return 'redraw', 'visible exterior line or shadow'
    collar = ndi.binary_dilation(envelope, NEIGHBORS, iterations=2) & ~envelope
    if np.count_nonzero(collar & (alpha >= 128)) < .97 * collar.sum():
        return 'redraw', 'white border too thin or incomplete'
    distances = rim_widths(alpha, envelope)
    if not len(distances) or np.median(distances) < max(2, width - 2):
        return 'redraw', 'white border too thin'
    if np.median(distances) > width + 1 or np.percentile(distances, 95) > width + 3:
        return 'redraw', 'white border too thick or uneven'
    return 'keep', 'thin continuous white border'


def polish_sheet(rgba, width, gap, max_trim):
    """Polish independently visible stickers at their original locations."""
    from silhouette import strip_white_rim

    visible = rgba[..., 3] > 0
    if visible.all() or not visible.any():
        raise ValueError('Polishing needs a transparent PNG with visible stickers.')
    labels, count = ndi.label(visible, NEIGHBORS)
    areas = np.bincount(labels.ravel())
    largest = areas[1:].max()
    floor = max(1, min(36, round(largest * .15)))
    result = rgba.copy()
    actions = []
    for index, box in enumerate(ndi.find_objects(labels), 1):
        if areas[index] < floor:
            continue
        y, x = box
        region = np.s_[max(0, y.start - gap - 2):y.stop + gap + 2,
                       max(0, x.start - gap - 2):x.stop + gap + 2]
        member = labels[region] == index
        tile = rgba[region].copy()
        tile[~member] = 0
        artwork = strip_white_rim(tile[..., :3], member, max_trim)
        action, reason = inspect_border(tile, artwork, width) if width else ('redraw', 'zero border width requested')
        polished = 0
        finished = action == 'redraw' and width > 0 and has_finished_rim(tile, width)
        if finished:
            action, reason = 'keep', 'verified smooth white exterior'
        elif action == 'keep':
            candidate, polished = smooth_edge(tile, artwork)
            if polished:
                others = (result[region][..., 3] > 0) & ~member
                blocked = ndi.binary_dilation(others, NEIGHBORS, iterations=gap)
                candidate[(~member) & blocked] = 0
                occupied = candidate[..., 3] > 0
                polished = int(np.count_nonzero(np.any(tile != candidate, axis=2)))
                if polished and ndi.label(occupied, NEIGHBORS)[1] == 1:
                    result[region][member | occupied] = candidate[member | occupied]
                    action, reason = 'polish', 'small irregularities in the outer white edge'
                elif polished:
                    action, reason, polished = 'skip', 'polishing would split the component', 0
        else:
            action = 'skip'
        actions.append({'source_label': index, 'action': action, 'reason': reason,
                        'polished_pixels': polished})
    if ndi.label(result[..., 3] > 0, NEIGHBORS)[1] != count:
        raise RuntimeError('Polishing changed the number of visible components.')
    details = {'stage': 'polish', 'border_actions': actions,
               'polished_pixels': sum(item['polished_pixels'] for item in actions)}
    skipped = [item for item in actions if item['action'] == 'skip']
    if skipped:
        reasons = ', '.join(dict.fromkeys(item['reason'] for item in skipped))
        details['review_note'] = f'Skipped {len(skipped)} component(s) during polishing ({reasons}).'
    return result, details
