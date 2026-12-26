"""Inspect and smooth the exterior of individual white die-cut borders."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

NEIGHBORS = np.ones((3, 3), dtype=bool)


def straight_keyline(part, pale, dark, edge, *, baked_matte=False):
    """Trace a long, thin printed keyline through small gaps in the ink."""
    x = np.arange(part.shape[1])
    ink = part & dark & (x >= edge[:, None] - 24)
    leading = np.max(np.where(ink, x, -1), axis=1)
    counts = np.bincount(leading[leading >= 0], minlength=part.shape[1])
    # Antialiasing against the baked matte can move the line by a pixel.
    line = (np.convolve(counts, [1, 2, 1], mode='same') if baked_matte else counts).argmax()
    aligned = (leading >= 0) & (abs(leading - line) <= 1)
    sample = aligned if baked_matte else leading == line
    if sample.sum() < max(40, len(edge) * .25):
        return line, np.zeros(len(edge), dtype=bool)
    near, far = (3, 8) if baked_matte else (1, 5)
    paper_inside = pale[:, max(0, line - far):max(0, line - near)]
    if not paper_inside.size or paper_inside[sample].mean() < .90:
        return line, np.zeros(len(edge), dtype=bool)
    supported = ndi.binary_closing(aligned, np.ones(23, dtype=bool))
    runs, _ = ndi.label(supported)
    lengths = np.bincount(runs)
    support = np.bincount(runs[aligned], minlength=len(lengths))
    reliable = (lengths >= max(40, len(edge) * .25)) & (support >= .60 * lengths)
    reliable[0] = False
    return line, reliable[runs]


def pale_overhang_at_keyline(part, pale, dark, edge, margin, *, baked_matte=False):
    line, trace = straight_keyline(part, pale, dark, edge, baked_matte=baked_matte)
    if not trace.any():
        return np.zeros_like(part)
    x = np.arange(part.shape[1])
    distance = ndi.distance_transform_edt(~trace)
    # Protect the outermost pixel of the actual keyline when the fitted
    # position and the ink disagree by a pixel.
    leading = line
    if baked_matte:
        ink = part & dark & (abs(x - line) <= 1)
        leading = np.max(np.where(ink, x, line), axis=1)
    cutoff = leading + margin + distance
    excess = part & (x > cutoff[:, None])
    safe = (edge - cutoff <= 24) & ~np.any(excess & ~pale, axis=1)
    return excess & safe[:, None]


def short_pale_tabs(part, pale, printed, edge, baseline):
    """Trim small pale tabs between clean shoulders of a slanted print edge."""
    tabs = np.zeros_like(part)
    runs = np.flatnonzero(np.diff(np.r_[False, edge > baseline, False])).reshape(-1, 2)
    x = np.arange(part.shape[1])
    for start, stop in runs:
        if start < 3 or stop + 3 >= len(edge) or stop - start > 42:
            continue
        rows = np.arange(start - 1, stop + 1)
        shoulders = edge[[start - 1, stop]]
        if shoulders.min() < 12 or abs(shoulders[1] - shoulders[0]) > .55 * (len(rows) - 1):
            continue
        line = np.rint(np.linspace(*shoulders, len(rows))[1:-1]).astype(np.intp)
        depth = edge[start:stop] - line
        if depth.max() < 2 or depth.max() > 14:
            continue
        evidence = (x >= line[:, None] - 3) & (x <= line[:, None] + 2)
        if np.mean(np.any(printed[start:stop] & part[start:stop] & evidence, axis=1)) < .60:
            continue
        retained = np.max(np.where(part[start:stop] & ~pale[start:stop], x, -1), axis=1)
        cut = np.maximum(line, retained)
        tabs[start:stop] |= part[start:stop] & (x > cut[:, None])
    return tabs


def tabs_against_print(part, pale, printed, edge):
    """Find short overhangs with a continuous printed edge underneath."""
    x = np.arange(part.shape[1])
    leading = np.max(np.where(part & printed & (x >= edge[:, None] - 14), x, -1), axis=1)
    gap = edge - leading
    backed = (leading >= 0) & (gap >= 3) & (gap <= 12)
    result = np.zeros_like(part)
    runs = np.flatnonzero(np.diff(np.r_[False, backed, False])).reshape(-1, 2)
    for first, stop in runs:
        if first < 1 or stop >= len(edge) or not 2 <= stop - first <= 20:
            continue
        trace = leading[first - 1:stop + 1]
        if (trace < 0).any() or (abs(np.diff(trace)) > 2).any():
            continue
        if gap[first - 1] > 2 or gap[stop] > 2:
            continue
        # Keep a pixel of antialiasing immediately outside the printed edge.
        excess = part[first:stop] & (x > leading[first:stop, None] + 1)
        result[first:stop] = excess & np.all(~excess | pale[first:stop], axis=1)[:, None]
    return result


def pale_corner_tabs(member, pale, printed):
    """Find small pale caps that extend beyond a visible printed corner."""
    y, x = np.ogrid[-5:6, -5:6]
    opened = ndi.binary_opening(member, x * x + y * y <= 25)
    labels, count = ndi.label(member & ~opened, NEIGHBORS)
    area = np.bincount(labels.ravel())
    light = np.bincount(labels[pale], minlength=count + 1)
    ink = np.bincount(labels[printed], minlength=count + 1)
    caps = (area >= 8) & (area <= 120) & (light >= .92 * area) & (ink > 0)
    caps[0] = False
    return caps[labels] & pale


def pale_edge_ridges(rgba, labels=None, margin=5, *, tabs_only=False, baked_matte=False):
    """Find short pale protrusions along an otherwise continuous sticker edge."""
    visible = rgba[..., 3] > 0
    if labels is None:
        labels, _ = ndi.label(visible, NEIGHBORS)
    removed = np.zeros(visible.shape, dtype=bool)
    for index, box in enumerate(ndi.find_objects(labels), 1):
        member = labels[box] == index
        if min(member.shape) < 50:
            continue
        rgb = rgba[box][..., :3]
        low = rgb.min(axis=2)
        chroma = np.ptp(rgb, axis=2)
        pale = ((low >= 210) & (chroma <= 36)) | ((low >= 190) & (chroma <= 14))
        dark = rgb.max(axis=2) < 125
        printed = (rgb.max(axis=2) < 190) | (chroma >= 45)
        keyline_cuts = []
        for side in range(4):
            part = np.rot90(member, side)
            light = np.rot90(pale, side)
            x = np.arange(part.shape[1])
            edge = np.max(np.where(part, x, -1), axis=1)
            baseline = ndi.grey_opening(edge, size=49)
            tabs = short_pale_tabs(part, light, np.rot90(printed, side), edge, baseline)
            if tabs_only:
                # A faint gray line left by the old rim can sit outside the
                # actual dark outline. Require a darker trace to back a cut.
                residue = pale | ((low >= 160) & (chroma <= 22))
                ink = (rgb.max(axis=2) < 160) | (chroma >= 45)
                tabs |= tabs_against_print(part, np.rot90(residue, side), np.rot90(ink, side), edge)
                removed[box] |= np.rot90(tabs, -side)
                continue
            depth = edge - baseline
            # Follow the fitted edge up to the outermost printed pixel.
            # A white halo beyond that point can still be removed.
            printed_edge = np.max(np.where(part & ~light, x, -1), axis=1)
            cutoff = np.maximum(baseline, printed_edge)
            excess = part & (x > cutoff[:, None])
            shallow = (depth >= 2) & (depth <= 16) & (baseline >= 16)
            smooth = (ndi.maximum_filter1d(baseline, size=15) -
                      ndi.minimum_filter1d(baseline, size=15)) <= 3
            runs, count = ndi.label(depth > 0)
            lengths = np.bincount(runs)
            steps = np.abs(np.diff(edge, prepend=edge[0])) >= 2
            stepped = steps | np.r_[steps[1:], False]
            abrupt = np.bincount(runs[stepped], minlength=count + 1) > 0
            short = (runs > 0) & abrupt[runs] & (lengths[runs] <= min(42, part.shape[0] * .5))
            safe = short & (smooth | (lengths[runs] <= 16))
            trim = shallow & safe
            trim |= ndi.binary_dilation(trim, iterations=2) & safe & (depth == 1)
            # A row of equally spaced pale teeth is a checker fringe when the
            # underlying edge is straight. Fit through the gaps in one pass.
            starts = np.flatnonzero((runs > 0) & (runs != np.r_[0, runs[:-1]]))
            ends = np.flatnonzero((runs > 0) & (runs != np.r_[runs[1:], 0])) + 1
            if len(starts) >= 3:
                peaks = ndi.maximum(depth, runs, index=np.arange(1, count + 1))
                centers = (starts + ends) / 2
                spacing = np.diff(centers)
                regular = (spacing >= 18) & (spacing <= 52)
                train = (regular[:-1] & regular[1:] &
                         (abs(spacing[:-1] - spacing[1:]) <= 5))
                supported = np.convolve(train, [1, 1, 1], mode='full') > 0
                accepted = np.r_[False, supported & (peaks >= 4) & (peaks <= 16)]
                trim |= accepted[runs] & (depth > 0) & (baseline >= 16)
            # A lone pale nub can also sit at the pole of a continuous curve.
            # Require the entire protrusion to be unprinted before a longer cut.
            unprinted = ~np.any(part & (x > baseline[:, None]) & ~light, axis=1)
            trim |= short & smooth & unprinted & (depth <= 22) & (depth > 16) & (baseline >= 16)
            keyline = pale_overhang_at_keyline(part, light, np.rot90(dark, side), edge, margin,
                                              baked_matte=baked_matte)
            if baked_matte and keyline.any():
                keyline_cuts.append(np.rot90(keyline, -side))
            cut = (excess & trim[:, None]) | keyline
            removed[box] |= np.rot90(cut | tabs, -side)
        if tabs_only:
            removed[box] |= pale_corner_tabs(member, pale, printed)
        if removed[box].any():
            remainder, count = ndi.label(member & ~removed[box], NEIGHBORS)
            if count > 1:
                largest = np.bincount(remainder.ravel())[1:].argmax() + 1
                chips = (remainder > 0) & (remainder != largest)
                if baked_matte and chips.sum() <= .01 * member.sum() and np.all(pale[chips]):
                    removed[box] |= chips
                else:
                    removed[box] &= ~member
                    # A shape-based candidate may conflict with a supported
                    # keyline elsewhere on this sticker. Keep independent
                    # source-line cuts that leave the silhouette connected.
                    for keyline in keyline_cuts:
                        candidate = removed[box] | keyline
                        if ndi.label(member & ~candidate, NEIGHBORS)[1] == 1:
                            removed[box] = candidate
    return removed


def finish_straight_keylines(rgba, width):
    """Make the exterior white margin uniform along a proven straight cut."""
    member = rgba[..., 3] > 0
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    pale = (rgb.min(axis=2) >= 210) & (np.ptp(rgb, axis=2) <= 36)
    ink = rgb.max(axis=2) < 125
    fill = np.zeros_like(member)
    trim = np.zeros_like(member)
    for side in range(4):
        part = np.rot90(member, side)
        x = np.arange(part.shape[1])
        edge = np.max(np.where(part, x, -1), axis=1)
        line, trace = straight_keyline(part, np.rot90(pale, side), np.rot90(ink, side), edge)
        if not trace.any():
            continue
        target = min(part.shape[1] - 1, line + width)
        nicks = trace & (edge >= line - 1) & (target - edge <= 6)
        opacity = np.rot90(alpha, side)
        pale_edge = np.rot90(pale, side)
        unprinted = (opacity == 0) | ((opacity < 255) & pale_edge)
        additions = (nicks[:, None] & (x > line) & (x >= edge[:, None] - 1) &
                     (x <= target) & unprinted)
        fill |= np.rot90(additions, -side)
        excess = part & (x > target)
        safe = trace & (edge - target <= 16) & ~np.any(excess & ~pale_edge, axis=1)
        trim |= np.rot90(excess & safe[:, None], -side)
    fill &= ~trim
    if (trim | fill).any() and ndi.label((member & ~trim) | fill, NEIGHBORS)[1] != 1:
        trim[:] = False
        fill[:] = False
    return trim, fill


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


def smooth_wide_rim(tile, footprint, width):
    """Fit a subpixel rim to broad, nearly convex stickers."""
    if width < 3 or not footprint.any():
        return None
    box, = ndi.find_objects(footprint.astype(np.uint8))
    shape = footprint[box].shape
    short, long = sorted(shape)
    if short < 64 or not 3 * short <= long <= 6 * short or footprint[box].mean() < .85:
        return None
    if convex_hull_image(footprint[box]).sum() > 1.025 * footprint.sum():
        return None
    return fit_white_outline(tile, footprint, width, min(5, width))


def signed_edge_distance(shape, pad=12):
    padded = np.pad(shape, pad)
    distance = ndi.distance_transform_edt(~padded) - ndi.distance_transform_edt(padded)
    return distance - .5 * np.sign(distance)


def fit_white_outline(tile, footprint, width, scale, canonical=False):
    # Anchor the contour to artwork so repeated polishing uses the same curve.
    pad = int(np.ceil(width)) + 12
    field = ndi.gaussian_filter(signed_edge_distance(footprint, pad), scale)[pad:-pad, pad:-pad]
    alpha = np.rint(255 * np.clip(width + .5 - field, 0, 1)).astype(np.uint8)
    if canonical:
        alpha = antialiased_coverage(alpha >= 128)
    changed = ~footprint & (alpha != tile[..., 3])
    visible = tile[..., 3] > 0
    band = ndi.binary_dilation(visible, NEIGHBORS, iterations=3)
    band &= ~ndi.binary_erosion(visible, NEIGHBORS, iterations=3)
    if (changed & ~band).any():
        return None
    if np.count_nonzero(np.abs(alpha.astype(np.int16) - tile[..., 3]) >= 32) < 8:
        return tile, 0
    polished = tile.copy()
    polished[changed] = 255
    polished[..., 3][changed] = alpha[changed]
    polished[changed & (alpha == 0)] = 0
    if ndi.label(polished[..., 3] > 0, NEIGHBORS)[1] != 1:
        return None
    return polished, int(changed.sum())


def smooth_rough_rim(tile, footprint, silhouette, width):
    """Remove visible steps from an existing antialiased outer contour."""
    if width < 3:
        return None
    pad = 12
    distance = signed_edge_distance(silhouette, pad)
    smoothed = ndi.gaussian_filter(distance, 2.7)[pad:-pad, pad:-pad]
    edge = distance[pad:-pad, pad:-pad]
    if np.count_nonzero((np.abs(edge) <= 1.5) & (np.abs(edge - smoothed) >= .60)) < 12:
        return None
    return fit_white_outline(tile, footprint, width + .5, 3.2, canonical=True)


def smooth_edge(tile, artwork, *, force=False, width=None, scale=1.6, polish_rough=False,
                minimum_width=0):
    """Antialias a short-scale contour while retaining the artwork and interior holes."""
    alpha = tile[..., 3]
    silhouette = ndi.binary_fill_holes(alpha >= 128, NEIGHBORS)
    if not silhouette.any():
        return tile, 0
    protected = ndi.binary_fill_holes(artwork, NEIGHBORS)
    if width is not None:
        wide = smooth_wide_rim(tile, protected, width)
        if wide is not None:
            return wide
    reach = 3 if force and scale >= 3 else 2
    edge = ndi.binary_dilation(silhouette, NEIGHBORS, iterations=reach)
    edge &= ~ndi.binary_erosion(silhouette, NEIGHBORS, iterations=reach)
    exterior = edge & ~protected
    pinholes = rim_pinholes(alpha, protected)
    if not force and not pinholes.any():
        canonical = antialiased_coverage(silhouette)
        if np.array_equal(alpha[exterior], canonical[exterior]):
            if polish_rough and width is not None:
                fitted = smooth_rough_rim(tile, protected, silhouette, width)
                if fitted is not None:
                    return fitted
            return tile, 0
    coverage = ndi.gaussian_filter(silhouette.astype(np.float32), scale, mode='constant')
    smooth_shape = np.where(exterior, coverage >= .5, silhouette)
    if minimum_width:
        minimum = ndi.binary_dilation(protected, NEIGHBORS, iterations=minimum_width)
        smooth_shape |= minimum & exterior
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


def rim_surface_defects(tile, artwork, width):
    """Check the new or reused rim against the retained artwork contour."""
    solid = tile[..., 3] >= 128
    exterior = ndi.binary_fill_holes(artwork, NEIGHBORS)
    distance = ndi.distance_transform_cdt(~exterior, metric='chessboard')
    holes = new_rim_pinholes(tile, (exterior * 255).astype(np.uint8), artwork, width)
    if (holes & ~exterior).any():
        return 'pinholes in the rim'
    far = (tile[..., 3] > 0) & (distance > width + 2)
    gaps = (distance > 0) & (distance <= width - 2) & ~solid
    components, count = ndi.label(tile[..., 3] > 0, NEIGHBORS)
    if count > 1 and len(np.unique(components[artwork])) < count:
        return 'detached rim fragments'
    for pixels, name, minimum in ((far, 'spikes in the rim', 5),
                                  (gaps, 'dents or gaps in the rim', 8)):
        groups, count = ndi.label(pixels, NEIGHBORS)
        if count and np.bincount(groups.ravel())[1:].max() >= minimum:
            return name
    if rough_rim_sections(solid, exterior).any():
        return 'rough rim edges or dents'
    return None


def rough_rim_sections(solid, exterior):
    """Map clusters of rough rim pixels outside the artwork footprint."""
    # Ignore single-pixel raster steps and isolated intentional corners.
    # Compare the solid white silhouette to a smoothed signed-distance field.
    shape = ndi.binary_fill_holes(solid, NEIGHBORS)
    field = signed_edge_distance(shape)
    contour = (abs(field) <= 1.5)
    variation = abs(field - ndi.gaussian_filter(field, 2.7))
    y, x = (slice(12, -12),) * 2
    uneven = (contour & (variation >= 1.15))[y, x] & ~exterior
    labels, _ = ndi.label(uneven, NEIGHBORS)
    return uneven & (np.bincount(labels.ravel())[labels] >= 20)


def round_radiated_rim_notches(tile, artwork, nominal, width, *, threshold=.60, reach=None, scale=1.5):
    """Soften flagged notches without painting beyond the radiated rim."""
    solid = tile[..., 3] >= 128
    exterior = ndi.binary_fill_holes(artwork, NEIGHBORS)
    rough = rough_rim_sections(solid, exterior)
    if not rough.any():
        return tile, 0
    region = ndi.binary_dilation(rough, NEIGHBORS, iterations=reach or max(4, width - 1))
    coverage = ndi.gaussian_filter((exterior | nominal).astype(np.float32), scale, mode='constant')
    rounded = (coverage >= threshold) & (exterior | nominal)
    inner = ndi.binary_dilation(exterior, NEIGHBORS, iterations=width - 2)
    outer = np.where(region, rounded | inner, solid)
    alpha = antialiased_coverage(outer)
    # Re-antialias the neighboring pixels without changing the rest of the rim.
    patch = nominal & ndi.binary_dilation(region, NEIGHBORS, iterations=2)
    changed = patch & (alpha != tile[..., 3])
    result = tile.copy()
    result[changed] = 255
    result[..., 3][changed] = alpha[changed]
    result[changed & (alpha == 0)] = 0
    return result, int(changed.sum())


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


def estimate_white_rim(rgba):
    """Summarize visible white rim thickness on a transparent sheet in pixels."""
    opaque = rgba[..., 3] >= 128
    if opaque.all() or not opaque.any():
        return None
    labels, _ = ndi.label(opaque, NEIGHBORS)
    areas = np.bincount(labels.ravel())
    minimum = max(36, round(.005 * areas[1:].max()))
    samples = []
    for index, box in enumerate(ndi.find_objects(labels), 1):
        if areas[index] < minimum:
            continue
        member = labels[box] == index
        rgb = rgba[box][..., :3]
        low, chroma = rgb.min(axis=2), np.ptp(rgb, axis=2)
        white = (low >= 240) & (chroma <= 9)
        # Small discolored spots in an older rim are not the artwork edge.
        ink = ndi.binary_opening(member & ~white, NEIGHBORS)
        if not ink.any():
            continue
        exterior = member & ~ndi.binary_erosion(ndi.binary_fill_holes(member, NEIGHBORS))
        rim = exterior & (low >= 225) & (chroma <= 14)
        if (exterior & white).sum() < .15 * exterior.sum():
            continue
        samples.append(ndi.distance_transform_edt(~ink)[rim])
    if not samples:
        return None
    low, typical, high = np.percentile(np.concatenate(samples), [10, 50, 90])
    return round(low), round(typical), round(high), len(samples)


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


def polish_through_faint_fringe(rgba, gap, max_trim, visible_labels):
    """Polish proven white rims that weak alpha residue made look joined."""
    from silhouette import strip_white_rim

    solid = rgba[..., 3] >= 96
    labels, count = ndi.label(solid, NEIGHBORS)
    if count < 2:
        return None
    areas = np.bincount(labels.ravel())
    substantial = areas[1:] >= 36
    if np.count_nonzero(substantial) <= np.count_nonzero(np.bincount(visible_labels.ravel())[1:] >= 36):
        return None

    result = rgba.copy()
    fringe = ~ndi.binary_fill_holes(solid, NEIGHBORS) & (rgba[..., 3] > 0)
    result[fringe] = 0
    actions = []
    for index, (y, x) in enumerate(ndi.find_objects(labels), 1):
        if areas[index] < 36:
            continue
        region = np.s_[max(0, y.start - 3):y.stop + 3, max(0, x.start - 3):x.stop + 3]
        member = labels[region] == index
        tile = rgba[region].copy()
        tile[~member] = 0
        artwork = strip_white_rim(tile[..., :3], member, max_trim)
        rim = member & ~artwork
        colors = tile[..., :3][rim]
        if not rim.any() or ((colors.min(axis=1) >= 235) & (np.ptp(colors, axis=1) <= 12)).mean() < .73:
            return None
        distances = rim_widths(tile[..., 3], artwork)
        if not len(distances) or not 2 <= np.median(distances) <= 9:
            return None
        # Use the source rim as the contour and leave the artwork pixels alone.
        candidate = tile.copy()
        candidate[..., :3][rim] = 255
        candidate, _ = smooth_edge(candidate, artwork, force=True, scale=2.5)
        others = solid[region] & ~member
        blocked = ndi.binary_dilation(others, NEIGHBORS, iterations=gap)
        candidate[~member & blocked] = 0
        occupied = candidate[..., 3] > 0
        if ndi.label(occupied, NEIGHBORS)[1] != 1:
            return None
        result[region][member | occupied] = candidate[member | occupied]
        changed = int(np.count_nonzero(np.any(tile != candidate, axis=2)))
        actions.append({'source_label': index, 'source_box': [x.start, y.start, x.stop, y.stop],
                        'action': 'polish', 'reason': 'white rim recovered from faint edge residue',
                        'polished_pixels': changed})
    if ndi.label(result[..., 3] > 0, NEIGHBORS)[1] != count:
        return None
    return result, {'stage': 'polish', 'border_actions': actions,
                    'polished_pixels': int(fringe.sum()) + sum(item['polished_pixels'] for item in actions)}


def polish_sheet(rgba, width, gap, max_trim):
    """Polish independently visible stickers at their original locations."""
    from silhouette import strip_white_rim

    visible = rgba[..., 3] > 0
    if visible.all() or not visible.any():
        raise ValueError('Polishing needs a transparent PNG with visible stickers.')
    ridges = pale_edge_ridges(rgba)
    if ridges.any():
        rgba = rgba.copy()
        rgba[ridges] = 0
        visible &= ~ridges
    labels, count = ndi.label(visible, NEIGHBORS)
    if width:
        recovered = polish_through_faint_fringe(rgba, gap, max_trim, labels)
        if recovered is not None:
            _, details = recovered
            details['pale_edge_ridge_pixels_removed'] = int(ridges.sum())
            details['polished_pixels'] += int(ridges.sum())
            return recovered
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
            candidate, polished = smooth_edge(tile, artwork, width=width, polish_rough=True,
                                              force=bool(ridges[region].any()))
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
                    action, reason, polished = 'skip', 'polishing would split the sticker', 0
        else:
            action = 'skip'
        if width:
            canvas = result[region]
            # Other stickers and existing spacing are outside the permissible fill.
            others = (labels[region] != 0) & ~member
            own_tile = np.where(~others[..., None], canvas, 0)
            trim, fill = finish_straight_keylines(own_tile, width)
            fill &= ~ndi.binary_dilation(others, NEIGHBORS, iterations=gap)
            if (trim | fill).any():
                canvas[trim] = 0
                canvas[fill] = 255
                polished += int((trim | fill).sum())
                action, reason = 'polish', 'smoothed the white margin along the printed cut line'
        actions.append({'source_label': index, 'source_box': [x.start, y.start, x.stop, y.stop],
                        'action': action, 'reason': reason, 'polished_pixels': polished})
    details = {'stage': 'polish', 'border_actions': actions,
               'pale_edge_ridge_pixels_removed': int(ridges.sum()),
               'polished_pixels': int(ridges.sum()) + sum(item['polished_pixels'] for item in actions)}
    if ndi.label(result[..., 3] > 0, NEIGHBORS)[1] != count:
        changed = np.any(result != rgba, axis=2)
        affected = ndi.binary_dilation(changed, NEIGHBORS)
        details['unverified_polish_labels'] = [int(label) for label in np.unique(labels[affected]) if label]
    return result, details
