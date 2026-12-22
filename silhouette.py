"""Find sticker silhouettes while preserving per-pixel artwork."""
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

EIGHT = np.ones((3, 3), dtype=bool)


def components(mask, minimum):
    labels, _ = ndi.label(mask, EIGHT)
    sizes = np.bincount(labels.ravel())
    ids = np.flatnonzero(sizes[1:] >= minimum) + 1
    return labels, ids


def checker_axis(lines, threshold):
    """Fit the grid boundaries along one axis from alternating edge runs."""
    candidates = []
    for line in lines:
        binary = line > threshold
        changes = np.flatnonzero(binary[1:] != binary[:-1]) + 1
        if len(changes) < 3:
            continue
        runs = np.diff(changes)
        pitch = np.median(runs)
        reliable = np.abs(runs - pitch) <= max(1, pitch * .16)
        if np.mean(reliable) < .70 and len(line) > 150:
            # A noisy swatch may generate brief extra transitions. Keep
            # the true one-pixel checker when it is already alternating.
            if np.mean(runs <= 2) < .90:
                binary = ndi.median_filter(binary.astype(np.uint8), size=3) > 0
                changes = np.flatnonzero(binary[1:] != binary[:-1]) + 1
                if len(changes) < 4:
                    continue
                runs = np.diff(changes)
                pitch = np.median(runs)
                reliable = np.abs(runs - pitch) <= max(1, pitch * .16)
            if np.mean(reliable) < .68:
                continue
        if pitch <= 2:
            pitches = np.array([pitch])
        else:
            # Resized grids have fractional strides. Fit the repeating phase
            # across the whole side while tolerating occluded transitions.
            radius = max(.45, pitch * .09)
            pitches = np.linspace(pitch - radius, pitch + radius, 201)
        harmonics = np.exp(2j * np.pi * changes / pitches[:, None]).mean(axis=1)
        best = int(np.argmax(np.abs(harmonics)))
        pitch = pitches[best]
        phase = (np.angle(harmonics[best]) / (2 * np.pi) * pitch) % pitch
        pattern = (np.floor((np.arange(len(line)) + .5 - phase) / pitch).astype(int) % 2).astype(bool)
        score = max(np.mean(binary == pattern), np.mean(binary != pattern))
        if score > .82:
            candidates.append((score, pitch, pattern))
    return max(candidates, key=lambda row: row[0], default=None)


def periodic_matte(gray, spread, low, high, px, py):
    """Use neighboring cells to recognize low-contrast baked checker paint."""
    contrast = high - low
    tolerance = max(3, contrast * .31)
    low_cells = (abs(gray - low) <= tolerance) & (spread < 13)
    high_cells = (abs(gray - high) <= tolerance) & (spread < 13)
    filtered = ndi.gaussian_filter(gray, .7)
    votes = np.zeros(gray.shape, np.uint8)
    for dy, dx in ((py, 0), (-py, 0), (0, px), (0, -px)):
        neighbor = ndi.shift(filtered, (dy, dx), order=1, mode='nearest', prefilter=False)
        votes += ((low_cells & (neighbor > (low + high) / 2 + contrast * .1)) |
                  (high_cells & (neighbor < (low + high) / 2 - contrast * .1)))
    seed = votes >= 2
    nearby = ndi.binary_dilation(seed, EIGHT, iterations=max(2, min(9, round(min(px, py) / 3))))
    neutral = (spread < 13) & (gray >= low - tolerance - 2) & (gray <= high + tolerance + 2)
    return seed | (nearby & neutral)


def checker_model(gray, spread, edge_gray):
    histogram = np.bincount(np.rint(edge_gray).astype(int), minlength=256)
    histogram = ndi.gaussian_filter1d(histogram.astype(float), 1)
    first = int(histogram.argmax())
    distance = np.abs(np.arange(256) - first)
    second = int(np.where(distance >= 5, histogram, 0).argmax())
    if histogram[second] < histogram[first] * .12:
        return None
    low, high = sorted((first, second))
    threshold = (low + high) / 2
    horizontal = checker_axis((gray[0], gray[-1], gray[2], gray[-3]), threshold)
    vertical = checker_axis((gray[:, 0], gray[:, -1], gray[:, 2], gray[:, -3]), threshold)
    if horizontal is None or vertical is None:
        return None
    _, px, x = horizontal
    _, py, y = vertical
    if not .8 <= px / py <= 1.25:
        return None
    parity = y[:, None] ^ x
    measured = gray > threshold
    sides = np.r_[measured[0] == parity[0], measured[-1] == parity[-1],
                  measured[:, 0] == parity[:, 0], measured[:, -1] == parity[:, -1]]
    score = float(sides.mean())
    tolerance = min(14, max(4, (high - low) * .27))
    swatch = np.minimum(abs(gray - low), abs(gray - high)) <= tolerance
    if high - low < 23 and min(px, py) >= 4:
        return periodic_matte(gray, spread, low, high, px, py)
    if .16 < score < .84:
        return None
    if score < .5:
        parity = ~parity
    expected = np.where(parity, high, low)
    matches = (spread <= 12) & (np.abs(gray - expected) <= tolerance)
    # Tiny phase rounding differences and antialiased transitions can occur
    # at square edges. Only there is either swatch accepted.
    transitions = (parity != np.roll(parity, 1, axis=0)) | (parity != np.roll(parity, 1, axis=1))
    near_transition = ndi.binary_dilation(transitions, EIGHT)
    return matches | (near_transition & swatch & (spread <= 12))


def lighter_paper_on_white_matte(pixel, gray, spread, edge_gray):
    """Keep coherent brighter artwork on an almost uniform white sheet."""
    low, high = np.percentile(edge_gray, [8, 92])
    if low < 235 or high > 251 or high - low > 3:
        return None
    # Require the same matte just inside the perimeter. A checkerboard
    # can have a nearly uniform outermost row after an image is cropped.
    edge_band = np.concatenate((gray[:8].ravel(), gray[-8:].ravel(),
                                gray[:, :8].ravel(), gray[:, -8:].ravel()))
    if np.mean(abs(edge_band - np.median(edge_gray)) <= 3) < .98:
        return None
    print_pixels = (pixel.max(axis=2) < min(229, low - 4)) | (spread > 13)
    brighter = ndi.median_filter(gray, size=3) > high + 2.3
    mask = ndi.binary_opening(print_pixels | brighter, EIGHT)
    body = ndi.binary_closing(mask, EIGHT, iterations=3)
    body = ndi.binary_fill_holes(body, EIGHT)
    labels, ids = components(body, max(36, round(body.size * .006)))
    kept = np.isin(labels, ids)
    if not .04 < kept.mean() < .80:
        return None
    if np.count_nonzero(kept & brighter & ~print_pixels) < .02 * kept.sum():
        return None
    sizes = np.bincount(labels.ravel())
    ink = np.bincount(labels[print_pixels], minlength=len(sizes))
    if np.any(ink[ids] < .12 * sizes[ids]):
        return None
    return mask & kept


def opaque_foreground(rgb, allow_grid=True):
    """Build a background mask from colors supported by the canvas perimeter."""
    h, w = rgb.shape[:2]
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int16)
    pixel = rgb.astype(np.int16)
    quantized = edge // 8
    swatches, counts = np.unique(quantized, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    dominant = swatches[order[0]]
    color = np.median(edge[np.all(quantized == dominant, axis=1)], axis=0)
    edge_delta = np.max(np.abs(edge - color), axis=1)
    spread = np.ptp(pixel, axis=2)
    gray = pixel.mean(axis=2)
    edge_neutral = np.ptp(edge, axis=1) <= 12
    edge_gray = edge.mean(axis=1)
    low = np.percentile(edge_gray, 8)
    high = np.percentile(edge_gray, 92)
    lighter_paper = lighter_paper_on_white_matte(pixel, gray, spread, edge_gray)
    if lighter_paper is not None:
        return lighter_paper, 'near_white_solid'
    # Near-white checker swatches can bracket the brightness of cream artwork.
    # When the canvas perimeter is nearly neutral, preserve the paper tint.
    near_white_matte = 245 <= low <= high <= 253
    if (allow_grid and 215 <= low and high >= 245 and (high - low >= 6 or near_white_matte)
            and np.mean(np.ptp(edge, axis=1) <= 4) >= .98):
        tinted_or_dark = (spread >= 5) | (pixel.max(axis=2) < min(229, low - 4))
        if high - low >= 6:
            # Near-neutral ink can have the same RGB as a checker swatch.
            # Look for solid paper where the surrounding grid varies.
            clipped = np.clip(gray, 238, 255)
            average = ndi.gaussian_filter(clipped, 4)
            flat = ndi.gaussian_filter(clipped ** 2, 4) - average ** 2 < 1.55 ** 2
            flat_edges = np.r_[flat[:6].ravel(), flat[-6:].ravel(),
                               flat[:, :6].ravel(), flat[:, -6:].ravel()]
            if flat_edges.mean() <= .10:
                paper = tinted_or_dark | (flat & (gray >= 234))
                paper = ndi.binary_opening(paper, EIGHT, iterations=2)
                paper = ndi.binary_closing(paper, EIGHT, iterations=5, border_value=1)
                base = ndi.binary_closing(ndi.binary_opening(tinted_or_dark, EIGHT),
                                          EIGHT, iterations=3, border_value=1)
                if np.count_nonzero(paper & ~base) >= .025 * base.sum():
                    return paper, 'pale_checkerboard'
        return tinted_or_dark, 'pale_checkerboard'
    model = checker_model(gray, spread, edge_gray) if allow_grid and min(h, w) >= 5 and edge_neutral.mean() > .75 else None
    if model is not None and model.mean() > .10:
        return ~model, 'checkerboard_grid'
    if float((edge_delta <= 24).mean()) >= .82:
        # Preserve edge-connected pale colors outside the measured background range.
        delta = np.max(np.abs(pixel - color), axis=2)
        tolerance = int(np.clip(np.percentile(edge_delta, 80) + 9, 11, 30))
        likely_background = delta <= tolerance
        if np.ptp(color) <= 10 and color.min() > 220:
            likely_background &= spread <= 12
        kind = 'solid'
        if color.max() <= 14:
            # Low-contrast halos on a dark matte are exterior debris. Strong
            # contours enclose and retain darker pixels inside the stickers.
            likely_background |= (pixel.max(axis=2) <= 38) & (spread <= 15)
    elif edge_neutral.mean() > .76 and low >= 92:
        # Across checker sizes the border identifies the range of neutral squares.
        # Recover enclosed white and ivory after the foreground outline is closed.
        likely_background = (spread <= 12) & (gray > max(87, low - 20))
        kind = 'checkerboard'
    else:
        raise ValueError('The canvas edge does not identify a consistent background')
    mask = ~likely_background
    return mask, kind


def strip_white_rim(rgb, mask, width):
    """Strip a thin neutral white band contiguous with the exterior."""
    if width == 0:
        return mask
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    spread = high - low
    white = (low >= 240) & (spread <= 9)
    core = _strip_rim_mask(white, mask, width)
    if core is not mask:
        return core
    # An ornament can share the original paper rim without touching the
    # main artwork. Keep substantial colored pieces as well as the body.
    core = _strip_rim_mask(white, mask, width, ornaments=spread > 35)
    if core is not mask:
        return core

    # A cream cut line can have a darker keyline on its artwork-facing side.
    # Require a coherent pale band and strong inner contrast before stripping
    # it, so a pale sticker background alone does not count as a cut line.
    pale = (low >= 225) & (high >= 236) & (spread <= 25)
    # The outermost pixels can be heavily tinted by the source antialias.
    inset = ndi.binary_erosion(mask, EIGHT)
    first_full_layer = inset & ~ndi.binary_erosion(inset, EIGHT)
    if not first_full_layer.any() or np.count_nonzero(first_full_layer & pale) < .85 * first_full_layer.sum():
        return mask
    core = _strip_rim_mask(pale, mask, width)
    removed = mask & ~core
    if not removed.any() or np.count_nonzero(removed & pale) < .90 * removed.sum():
        return mask
    inner_edge = core & ~ndi.binary_erosion(core, EIGHT)
    contrast = (high < 155) | ((spread > 30) & (low < 200))
    if np.count_nonzero(inner_edge & contrast) < .40 * inner_edge.sum():
        return mask
    return core


def _strip_rim_mask(white, mask, width, ornaments=None):
    # Inspect the white band from the artwork outward. Exterior antialiasing
    # and colored fringe can hide an otherwise continuous old rim when
    # measured only at the outer alpha boundary.
    artwork = mask & ~white
    envelope = ndi.binary_fill_holes(mask)
    for opening in (0, 1):
        body = (ndi.binary_opening(artwork, EIGHT) if opening else artwork)
        labels, count = ndi.label(body, EIGHT)
        if count == 0:
            continue
        areas = np.bincount(labels.ravel())
        dominant = areas[1:].argmax() + 1
        body = ndi.binary_fill_holes(labels == dominant)
        if ornaments is not None:
            sizes = np.bincount(labels[ornaments].ravel(), minlength=len(areas))
            ids = np.flatnonzero((areas >= max(80, .002 * areas[dominant])) &
                                 (areas <= .06 * areas[dominant]) & (sizes >= .45 * areas))
            ids = ids[(ids != 0) & (ids != dominant)]
            if not ids.size:
                continue
            nearby = ndi.distance_transform_cdt(~body, metric='chessboard') <= 2 * width
            attached = np.unique(labels[nearby & np.isin(labels, ids)])
            if not attached.size:
                continue
            body |= ndi.binary_fill_holes(np.isin(labels, attached))
        core = body & mask
        removed = mask & ~core
        if not removed.any() or core.sum() < .60 * mask.sum():
            continue
        if np.count_nonzero(removed & white) < .68 * removed.sum():
            continue

        padded = np.pad(body, 1)
        collar = ndi.binary_dilation(padded, EIGHT) & ~padded
        if np.count_nonzero(collar[1:-1, 1:-1] & mask & white) < .80 * collar.sum():
            continue

        # A junction between two old rims can be deep in the combined alpha.
        # Limit the trim from both sides while always retaining enclosed art.
        inner = ndi.binary_erosion(envelope, EIGHT, iterations=width)
        near_body = ndi.binary_dilation(body, EIGHT, iterations=width)
        over_width = removed & ~near_body
        if (over_width & inner).any() or np.count_nonzero(over_width & white) > .02 * removed.sum():
            continue
        if ornaments is not None or ndi.label(core, EIGHT)[1] == 1:
            return core

    # A dark or colored exterior line can be a second large component after
    # white is removed. A closed white band can still prove which side is art.
    if ornaments is not None:
        return mask
    white_labels, _ = ndi.label(mask & white, EIGHT)
    sizes = np.bincount(white_labels.ravel())
    if len(sizes) > 1:
        rim = white_labels == (sizes[1:].argmax() + 1)
        enclosed = ndi.binary_fill_holes(rim, EIGHT)
        core = (enclosed & ~rim) & mask
        if core.sum() >= .60 * mask.sum() and ndi.label(core, EIGHT)[1] == 1:
            from_core = ndi.distance_transform_cdt(~core, metric='chessboard')
            from_white = ndi.distance_transform_cdt(~enclosed, metric='chessboard')
            if (from_core[mask & ~core].max() <= width and
                    from_white[mask].max() <= min(5, width)):
                return core

    # Some source borders are partial or painted into only one side of the
    # silhouette. Without a coherent exterior rim, retain the artwork.
    return mask


def strip_tinted_rim(rgba, mask, width, white_core):
    """Find a warm exterior cut band without treating saturated ribbons as rim."""
    rgb = rgba[..., :3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    strong = (rgba[..., 3] >= 210) & ((low < 175) | (chroma > 70))
    warm = ((rgb[..., 0].astype(np.int16) - rgb[..., 2] >= 12) &
            (low >= 188) & (high >= 230) & (chroma <= 66))
    candidates = ((mask, 188, 66), (mask, 217, 40),
                  (white_core, 225, 32), (white_core, 229, 32))
    for base, minimum, maximum_chroma in candidates:
        pale = (low >= minimum) & (high >= 230) & (chroma <= maximum_chroma)
        core = _strip_rim_mask(pale, base, width)
        if (core & ~white_core).any():
            continue
        rim = white_core & ~core
        if not rim.any() or warm[rim].mean() < .35 or strong[rim].mean() > .012:
            continue
        collar = ndi.binary_dilation(np.pad(core, 1), EIGHT)[1:-1, 1:-1] & ~core
        if np.count_nonzero(collar & rim & warm) < .40 * collar.sum():
            continue
        if minimum == 188:
            inner_edge = core & ~ndi.binary_erosion(core, EIGHT)
            if strong[inner_edge].mean() < .55:
                continue
        elif minimum >= 225:
            # Measure the cut from the smooth exterior. Following the color
            # boundary directly can cut a notch through matching cream paper.
            pad = 10
            padded = np.pad(white_core, pad)
            depth = ndi.distance_transform_edt(padded) - ndi.distance_transform_edt(~padded)
            field = ndi.gaussian_filter(depth, 3)[pad:-pad, pad:-pad]
            inner_edge = core & ~ndi.binary_erosion(core, EIGHT)
            limit = min(width, np.median(field[inner_edge]))
            ink = ndi.binary_dilation(ndi.binary_opening(white_core & strong, EIGHT), EIGHT)
            supported = core & ~pale & (field >= limit - 1)
            bounded = white_core & ((field >= limit) | ink | supported)
            erased = white_core & ~bounded
            if ((erased & strong).any() or not erased.any() or warm[erased].mean() < .70
                    or ndi.label(bounded, EIGHT)[1] != 1):
                continue
            core = bounded
        return core
    return white_core


def strip_baked_paper_rim(rgb, mask, width, background):
    """Remove a warm paper halo when it is distinct from a pale solid matte."""
    if width < 6:
        return mask
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    pale = ((low >= 195) & (red >= 222) & (red >= green - 2) &
            (green >= blue - 2) & (high - low <= 65))
    depth = ndi.distance_transform_cdt(np.pad(ndi.binary_fill_holes(mask), 1),
                                      metric='chessboard')[1:-1, 1:-1]
    outer = mask & (depth <= 3)
    if np.count_nonzero(outer & pale) < .62 * outer.sum():
        return mask

    # Recover a connected body from the graphic edges and all artwork too
    # deep to trim. Opening discards flecks connected by a single noisy pixel.
    protected = mask & (depth > width)
    supported_art = ndi.binary_fill_holes(ndi.binary_opening(mask & ~pale, EIGHT))
    support = supported_art | protected
    labels, count = ndi.label(support, EIGHT)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    body = ndi.binary_fill_holes(labels == sizes[1:].argmax() + 1) & mask
    if (protected & ~body).any() or body.sum() < .65 * mask.sum():
        return mask

    # Leave a little original paper around engraving that crosses the frame.
    ink = body & (high < 145)
    padded = np.pad(body | (ndi.binary_dilation(ink, EIGHT, iterations=3) & mask), 5)
    closed = ndi.binary_closing(padded, EIGHT, iterations=5)[5:-5, 5:-5]
    body |= closed & mask
    removed = mask & ~body
    if (removed.sum() < .025 * mask.sum() or
            np.count_nonzero(removed & pale) < .97 * removed.sum() or
            np.median(blue[removed]) > background[2] - 8):
        return mask
    boundary = body & ~ndi.binary_erosion(body, EIGHT)
    if np.count_nonzero(boundary & ~pale) < .65 * boundary.sum():
        return mask
    # An isolated line or ornament beyond the candidate contour may be art.
    contrast = (high < 155) | ((low < 190) & (high - low > 32))
    fragments, _ = ndi.label(removed & contrast, EIGHT)
    if np.bincount(fragments.ravel())[1:].max(initial=0) >= 25:
        return mask
    return body


def white_fringe_mask(rgba):
    """Select shallow pale residue open to the exterior transparency."""
    visible = rgba[..., 3] > 0
    if visible.all():
        raise ValueError('White fringe cleanup needs a transparent PNG. Run --background-only first.')
    rgb = rgba[..., :3]
    pale = (rgb.min(axis=2) >= 165) & (np.ptp(rgb, axis=2) <= 45)
    labels, _ = ndi.label(visible, EIGHT)
    areas = np.bincount(labels.ravel())
    substantial = areas > 36
    substantial[0] = False
    near_artwork = ndi.binary_dilation(substantial[labels], EIGHT, iterations=6)
    removed = np.zeros(visible.shape, dtype=bool)
    for index, box in enumerate(ndi.find_objects(labels), 1):
        piece = labels[box] == index
        pale_piece = piece & pale[box]
        if not substantial[index]:
            if np.array_equal(pale_piece, piece) and (piece & near_artwork[box]).any():
                removed[box] |= piece
            continue

        # Measure from the exterior, so white surrounding a transparent
        # detail inside a sticker is outside the scope of the cleanup.
        envelope = np.pad(ndi.binary_fill_holes(piece, EIGHT), 1)
        depth = ndi.distance_transform_cdt(envelope, metric='chessboard')[1:-1, 1:-1]
        edge = pale_piece & (depth == 1)
        if not edge.any() or not np.array_equal(strip_white_rim(rgb[box], piece, 24), piece):
            continue

        islands, _ = ndi.label(pale_piece, EIGHT)
        candidates = np.setdiff1d(np.unique(islands[edge]), np.unique(islands[depth > 6]))
        trim = np.isin(islands, candidates)
        if not trim.any():
            continue

        # A genuine edge detail can be pale. If trimming would split the
        # sticker, proceed only when the detached bits are tiny exterior flecks.
        after, count = ndi.label(piece & ~trim, EIGHT)
        if not count:
            continue
        if count > 1:
            sizes = np.bincount(after.ravel())
            largest = sizes[1:].argmax() + 1
            flakes = (after != largest) & (after != 0)
            if (depth[flakes] > 6).any() or sizes[1:].sum() - sizes[largest] > 36:
                continue
            trim |= flakes
        removed[box] |= trim
    return removed


def stripped_rim_residue(rgba, vicinity):
    """Find pale fringe and thin leftover strands near a just-removed rim."""
    residue = white_fringe_mask(rgba) & vicinity
    visible = rgba[..., 3] > 0
    labels, _ = ndi.label(visible, EIGHT)
    for index, box in enumerate(ndi.find_objects(labels), 1):
        nearby = vicinity[box]
        if not nearby.any():
            continue
        original = labels[box] == index
        trim = residue[box] & original
        part = original & ~trim
        opened = ndi.binary_opening(part, EIGHT, iterations=2)
        strands, count = ndi.label(part & ~ndi.binary_dilation(opened, EIGHT), EIGHT)
        sizes = np.bincount(strands.ravel())
        rgb = rgba[box][..., :3]
        low = rgb.min(axis=2)
        pale = (low >= 180) & (np.ptp(rgb, axis=2) <= 65)
        outside = np.bincount(strands[~nearby], minlength=count + 1)
        ink = np.bincount(strands[low < 160], minlength=count + 1)
        pale_count = np.bincount(strands[pale], minlength=count + 1)
        removable = (outside == 0) & (ink == 0) & (pale_count >= .8 * sizes) & (sizes <= 420)
        removable[0] = False
        trim |= removable[strands]
        if trim.any():
            kept, count = ndi.label(original & ~trim, EIGHT)
            if count > 1:
                sizes = np.bincount(kept.ravel())
                flakes = (kept > 0) & (kept != sizes[1:].argmax() + 1)
                if flakes.sum() > 36 or (flakes & ~(nearby & pale)).any():
                    trim[:] = False
                else:
                    trim |= flakes
            residue[box][original] = trim[original]
    return residue


def stray_margin_lines(alpha):
    """Find long, thin rows or columns of source residue near a transparent edge."""
    visible = alpha >= 96
    removed = np.zeros_like(visible)
    for source, target in ((visible, removed), (visible.T, removed.T)):
        height, width = source.shape
        band = max(4, round(.025 * height))
        thickness = max(2, round(.013 * height))
        for edge, result in ((source, target), (source[::-1], target[::-1])):
            rows = np.zeros(band, dtype=bool)
            for y, row in enumerate(edge[:band]):
                if row.sum() < .32 * width:
                    continue
                ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
                rows[y] = (ends[1::2] - ends[::2]).max() >= .06 * width
            for start, end in np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2):
                if end - start > thickness or end >= band - 2:
                    continue
                # Artwork that starts with a long flat side stays wide below it.
                if edge[end:end + 3].sum(axis=1).max() >= .32 * width:
                    continue
                if edge[end].sum() <= .03 * width:
                    end += 1
                result[start:end] = True
    return removed & (alpha > 0)


def recover_checkerboard_artwork(rgb, mask):
    """Recover neutral paper and fine ink that interrupt the exterior checker pattern."""
    gray = rgb.mean(axis=2)
    edge = np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]
    low, high = np.percentile(edge, (8, 92))
    grid = checker_axis((gray[:, 0], gray[:, -1], gray[:, 2], gray[:, -3]), (low + high) / 2)
    if grid is None or grid[1] < 12 or high - low < 6:
        return mask

    # Flatten ink texture for the paper measurement. The footprint is smaller
    # than a checker square, so intact background squares still alternate.
    paper = ndi.grey_closing(gray, size=(9, 9))
    clipped = np.clip(paper, 238, 255)
    average = ndi.gaussian_filter(clipped, 4)
    flat = ndi.gaussian_filter(clipped ** 2, 4) - average ** 2 < 1.55 ** 2
    dark = rgb.max(axis=2) < 220
    candidate = mask | dark | (flat & (paper >= 234))
    candidate = ndi.binary_opening(candidate, EIGHT, iterations=2)
    candidate = ndi.binary_closing(candidate, EIGHT, iterations=5)
    added, count = ndi.label(ndi.binary_fill_holes(candidate) & ~mask, EIGHT)
    area = np.bincount(added.ravel())
    ink = np.bincount(added[dark], minlength=count + 1)
    supported = (area >= 25) & (ink >= np.maximum(8, .025 * area))
    supported[0] = False
    restored = supported[added]
    if not restored.any():
        return mask

    # Recovery can reach across a narrow gutter. Keep existing sticker
    # silhouettes separate by leaving a seam in the newly recovered pixels.
    bodies, ids = components(mask, round(mask.size * .014))
    if len(ids) > 1:
        bodies[~np.isin(bodies, ids)] = 0
        nearest = ndi.distance_transform_edt(bodies == 0, return_distances=False, return_indices=True)
        owners = bodies[tuple(nearest)]
        seam = ndi.maximum_filter(owners, footprint=EIGHT) != ndi.minimum_filter(owners, footprint=EIGHT)
        restored &= ~ndi.binary_dilation(seam, EIGHT)
    return mask | restored


def restore_fine_checkerboard_ink(rgb, mask):
    """Restore dark print immediately beside a sticker on a pale checkerboard."""
    dark = rgb.max(axis=2) < 190
    nearby = ndi.binary_dilation(mask, EIGHT, iterations=7)
    ink = dark & nearby & ~mask
    if not ink.any():
        return mask
    # Closing joins subpixel breaks in the printed outline. Fill only nearby
    # paper it encloses, keeping the original gutter between stickers.
    outline = ndi.binary_closing(mask | ink, EIGHT)
    return mask | ink | (ndi.binary_fill_holes(outline, EIGHT) & nearby)


def recover_straight_checkerboard_edges(rgb, mask):
    """Trace a gray source outline through repeating pale protrusions."""
    edge_rgb = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    line_limit = min(228, int(np.percentile(edge_rgb.min(axis=1), 10)) - 12)
    labels, ids = components(mask, round(mask.size * .014))
    boxes = ndi.find_objects(labels)
    fixed = mask.copy()
    for index in ids:
        y, x = boxes[index - 1]
        region = np.s_[max(0, y.start - 10):y.stop + 10, max(0, x.start - 10):x.stop + 10]
        member = labels[region] == index
        pixels = rgb[region]
        high, low = pixels.max(axis=2), pixels.min(axis=2)
        gray_line = (low >= 125) & (high <= line_limit) & (high - low <= 12)
        pale = (low >= 125) & (high - low <= 35)
        keep = member.copy()
        for side in range(4):
            part = np.rot90(member, side)
            rows = np.arange(part.shape[0])
            cols = np.arange(part.shape[1])
            edge = np.max(np.where(part, cols, -1), axis=1)
            search = (cols >= edge[:, None] - 24) & (cols <= edge[:, None] + 5)
            seen = search & np.rot90(gray_line, side)
            line = int(seen.sum(axis=0).argmax())
            points = seen[:, max(0, line - 1):line + 2].any(axis=1)
            span = np.flatnonzero(points)
            if len(span) < max(60, .50 * np.count_nonzero(edge >= 0)):
                continue
            excess = edge - line
            tabs, count = ndi.label((excess >= 3) & points)
            sizes = np.bincount(tabs)
            # Adjacent checker tabs can join into a single bright strip along
            # a white panel. A long run is corroborated by the same source line.
            long_strip = count > 0 and sizes[1:].max() >= max(80, .30 * len(span))
            if not long_strip and np.count_nonzero(sizes[1:] >= 3) < 2:
                continue
            supported = (rows >= span[0]) & (rows <= span[-1]) & (abs(excess) <= 24)
            band = supported[:, None] & (cols > np.minimum(edge, line + 1)[:, None])
            band &= cols <= np.maximum(edge, line + 1)[:, None]
            safe = np.all(~band | np.rot90(pale, side), axis=1)
            remove = band & safe[:, None] & (cols > line + 1)
            add = band & safe[:, None] & (cols <= line + 1)
            keep &= ~np.rot90(remove, -side)
            keep |= np.rot90(add, -side) & (labels[region] == 0)
        if ndi.label(keep, EIGHT)[1] == 1:
            fixed[region] = (fixed[region] & ~member) | keep
    return fixed


def recover_curved_checkerboard_edges(rgb, mask):
    """Recover a closed source contour when pale checker tabs protrude past it."""
    edge_rgb = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    line_limit = min(235, int(np.percentile(edge_rgb.min(axis=1), 10)) - 4)
    labels, ids = components(mask, round(mask.size * .014))
    boxes = ndi.find_objects(labels)
    fixed = mask.copy()
    for index in ids:
        y, x = boxes[index - 1]
        region = np.s_[max(0, y.start - 8):y.stop + 8, max(0, x.start - 8):x.stop + 8]
        owners = labels[region]
        member = owners == index
        pixels = rgb[region]
        high, low = pixels.max(axis=2), pixels.min(axis=2)
        chroma = high - low
        inside = ndi.distance_transform_edt(member)
        outside = ndi.distance_transform_edt(~member)
        band = (inside <= 24) & (outside <= 4) & ((owners == index) | (owners == 0))
        # A circular or scalloped contour can switch from a faint gray
        # outline to the saturated edge of the print along its perimeter.
        trace = band & ((high <= line_limit) | (chroma >= 75))
        closed = ndi.binary_closing(trace, EIGHT, iterations=3)
        enclosed, count = ndi.label(ndi.binary_fill_holes(closed, EIGHT), EIGHT)
        if not count:
            continue
        sizes = np.bincount(enclosed.ravel())
        body = enclosed == (sizes[1:].argmax() + 1)
        if not .94 <= body.sum() / member.sum() <= 1.025:
            continue
        removal = member & ~ndi.binary_dilation(body, EIGHT)
        addition = body & (owners == 0) & (outside <= 4)
        pale = (low >= 190) & (chroma <= 30)
        # Require localized overhangs. A separate continuous pale margin
        # belongs to the rim pass even if its inner keyline is detectable.
        if (np.count_nonzero(removal & (inside >= 5)) < 12
                or removal[inside == 1].mean() > .45 or np.any(removal & ~pale)):
            continue
        keep = (member & ~removal) | addition
        if ndi.label(keep, EIGHT)[1] == 1:
            fixed[region] = (fixed[region] & ~member) | keep
    return fixed


def remove_checkerboard_projections(rgb, mask):
    """Drop exterior tabs that match the measured checker colors and grid phase."""
    gray = rgb.mean(axis=2)
    edges = np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]
    low, high = np.percentile(edges, [10, 90])
    if high - low < 7:
        return mask
    midpoint = (low + high) / 2
    x_axis = checker_axis((gray[0], gray[-1], gray[2], gray[-3]), midpoint)
    y_axis = checker_axis((gray[:, 0], gray[:, -1], gray[:, 2], gray[:, -3]), midpoint)
    if x_axis is None or y_axis is None:
        return mask
    x_score, x_pitch, x = x_axis
    y_score, y_pitch, y = y_axis
    if min(x_score, y_score) < .94 or min(x_pitch, y_pitch) < 10 or not .9 <= x_pitch / y_pitch <= 1.1:
        return mask
    parity = y[:, None] ^ x
    measured = gray > midpoint
    agreement = measured == parity
    edge_agreement = np.r_[agreement[0], agreement[-1], agreement[:, 0], agreement[:, -1]].mean()
    neutral = np.ptp(rgb, axis=2) <= 9
    tolerance = max(3, (high - low) * .23)
    dark_checks = neutral & (abs(gray - low) <= tolerance)
    light_checks = neutral & (abs(gray - high) <= tolerance)
    consistent_grid = max(edge_agreement, 1 - edge_agreement) >= .94
    if consistent_grid:
        if edge_agreement < .5:
            parity = ~parity
        matches = np.where(parity, light_checks, dark_checks)
    else:
        # Generated checker mats can reset phase between sides of the sheet.
        # Validate the shade against actual exposed checks one pitch away.
        votes = np.zeros(mask.shape, dtype=np.uint8)
        for dy, dx in ((-round(y_pitch), 0), (round(y_pitch), 0),
                       (0, -round(x_pitch)), (0, round(x_pitch))):
            darker = ndi.shift(dark_checks & ~mask, (dy, dx), order=0)
            lighter = ndi.shift(light_checks & ~mask, (dy, dx), order=0)
            votes += (light_checks & darker) | (dark_checks & lighter)
        matches = (votes > 0) & (light_checks | dark_checks)
        parity = light_checks
    # Confirm that both checker shades are visible immediately outside the
    # provisional silhouette. Similar white paper alone is weak evidence.
    radius = min(14, round(min(x_pitch, y_pitch) / 2))
    dark_matte = ndi.maximum_filter(~mask & matches & ~parity, size=4 * radius + 1)
    light_matte = ndi.maximum_filter(~mask & matches & parity, size=4 * radius + 1)
    supported = matches & dark_matte & light_matte
    y0, x0 = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    opened = ndi.binary_opening(mask, x0 * x0 + y0 * y0 <= radius * radius)
    labels, count = ndi.label(mask & ~opened, EIGHT)
    area = np.bincount(labels.ravel())
    evidence = np.bincount(labels[supported], minlength=count + 1)
    lighter = np.bincount(labels[supported & parity], minlength=count + 1)
    ink = np.bincount(labels[~neutral], minlength=count + 1)
    both_shades = (lighter >= 4) & (evidence - lighter >= 4)
    checker_like = (evidence >= .88 * area) & both_shades
    if not consistent_grid:
        # A protrusion can fit wholly within one check. Only accept that
        # with near-complete support from its exposed opposite neighbors.
        checker_like |= evidence >= .94 * area
    attached = np.bincount(labels[ndi.binary_dilation(opened, EIGHT)], minlength=count + 1)
    tabs = (area >= 10) & (area <= x_pitch * y_pitch) & checker_like & (ink == 0) & (attached > 0)
    tabs[0] = False
    residue = tabs[labels]
    if not residue.any():
        return mask
    cleaned = mask & ~residue
    if ndi.label(cleaned, EIGHT)[1] != ndi.label(mask, EIGHT)[1]:
        return mask
    return cleaned


def object_mask(rgba, allow_grid=True):
    alpha = rgba[..., 3]
    rgb = rgba[..., :3]
    low_alpha = alpha < 96
    alpha_mask = alpha >= 96
    edge = np.r_[low_alpha[0], low_alpha[-1], low_alpha[:, 0], low_alpha[:, -1]]
    if low_alpha.mean() > .035 and edge.mean() > .58:
        return alpha_mask, 'source_alpha'
    mask, kind = opaque_foreground(rgb, allow_grid=allow_grid)
    original_mask = mask
    # Close tiny defects in the inferred boundary. Artwork colors are copied
    # from the original after the background and any touching stickers are resolved.
    if kind in ('checkerboard_grid', 'pale_checkerboard'):
        mask = ndi.binary_opening(mask, EIGHT)
    mask = ndi.binary_closing(mask, EIGHT, iterations=3, border_value=1)
    mask = ndi.binary_fill_holes(mask) & (alpha > 0)
    if kind == 'pale_checkerboard' and mask.mean() < .80:
        # A wider close can merge neighboring cream paper panels. Prefer
        # the narrower mask when it retains the same area in more full bodies.
        tight = ndi.binary_opening(original_mask, EIGHT, iterations=2)
        tight = ndi.binary_closing(tight, EIGHT, iterations=2, border_value=1)
        tight = ndi.binary_fill_holes(tight) & (alpha > 0)
        minimum_body = round(mask.size * .018)
        _, wide_ids = components(mask, minimum_body)
        tight_labels, tight_ids = components(tight, minimum_body)
        sizes = np.bincount(tight_labels.ravel())[tight_ids]
        if (len(tight_ids) > len(wide_ids) and sizes.sum() >= .98 * mask.sum()
                and sizes.min() >= .40 * np.median(sizes)):
            mask = tight
        mask = recover_checkerboard_artwork(rgb, mask)
        mask = restore_fine_checkerboard_ink(rgb, mask)
        mask = recover_straight_checkerboard_edges(rgb, mask)
        mask = recover_curved_checkerboard_edges(rgb, mask)
        mask = remove_checkerboard_projections(rgb, mask) & (alpha > 0)
    edges = (mask[0], mask[-1], mask[:, 0], mask[:, -1])
    edge_fraction = max(side.mean() for side in edges)
    if kind in ('checkerboard_grid', 'pale_checkerboard') and (edge_fraction > .48 or mask.mean() > .80):
        return object_mask(rgba, allow_grid=False)
    if edge_fraction > .70:
        raise ValueError('Foreground fills a canvas edge; could not identify a sticker sheet')
    if not .04 < mask.mean() < .93:
        raise ValueError('Could not isolate the sheet background')
    return mask, kind


def grid_markers(distance, grid):
    cols, rows = grid
    height, width = distance.shape
    markers = np.zeros(distance.shape, dtype=np.int32)
    for row in range(rows):
        y0, y1 = (round(index * height / rows) for index in (row, row + 1))
        for col in range(cols):
            x0, x1 = (round(index * width / cols) for index in (col, col + 1))
            dy, dx = (y1 - y0) // 9, (x1 - x0) // 9
            y, x = y0 + dy, x0 + dx
            cell = distance[y:y1 - dy, x:x1 - dx]
            if not cell.size or cell.max() < 5:
                raise ValueError(f'Could not find sticker in grid cell {col + 1},{row + 1}')
            iy, ix = np.unravel_index(cell.argmax(), cell.shape)
            markers[y + iy, x + ix] = row * cols + col + 1
    return markers


def cut_with_markers(mask, distance, markers):
    count = int(markers.max())
    owner = watershed(-distance, markers, mask=mask, connectivity=EIGHT)
    # The seam stays one pixel wide. Further clearance is established by moving
    # whole stickers when rendering, so there is no need to shave the whole seam.
    seam = np.zeros(mask.shape, bool)
    for a, b in [(np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1]),
                 (np.s_[1:, 1:], np.s_[:-1, :-1]), (np.s_[1:, :-1], np.s_[:-1, 1:])]:
        seam[a] |= (owner[a] != owner[b]) & (owner[a] > 0) & (owner[b] > 0)
    owner[seam] = 0
    pieces = np.zeros(mask.shape, bool)
    for i, region in enumerate(ndi.find_objects(owner), 1):
        if region is None:
            raise ValueError('Segmentation could not retain every sticker')
        labels, _ = ndi.label(owner[region] == i, EIGHT)
        sizes = np.bincount(labels.ravel())
        largest = sizes[1:].argmax() + 1
        kept = labels == largest
        if kept.sum() < 40 or kept.sum() < .965 * (owner[region] == i).sum():
            raise ValueError('Segmentation would discard detached artwork')
        pieces[region] |= kept
    if ndi.label(pieces, EIGHT)[1] != count:
        raise ValueError('Segmentation did not produce independent silhouettes')
    return pieces, seam


def separation_details(rgba, seam, distance):
    remaining = seam.copy()
    seams, _ = ndi.label(seam, EIGHT)
    for index, (y, x) in enumerate(ndi.find_objects(seams), 1):
        # An old white rim can overlap another rim without touching the
        # artwork. Give slightly discolored rims a wider safety margin.
        box = np.s_[max(0, y.start - 12):y.stop + 12, max(0, x.start - 12):x.stop + 12]
        local = seams[box] == index
        rgb = rgba[box][..., :3]
        opaque = rgba[box][..., 3] >= 192
        pale = (rgb.min(axis=2) >= 191) & (np.ptp(rgb, axis=2) <= 64)
        ink = ndi.binary_opening(opaque & ~pale, EIGHT)
        if not ink.any() or pale[local].mean() < .6:
            continue
        clearance = ndi.distance_transform_edt(~ink)[local]
        colors = rgb[local]
        white = np.all((colors.min(axis=1) >= 235) & (np.ptp(colors, axis=1) <= 14))
        solid_seam = local & opaque
        pale_interior = solid_seam.any() and pale[solid_seam].all()
        closest = clearance.min()
        if ((white and closest >= 3) or (pale_interior and closest >= 4)
                or (closest >= 5 and np.median(clearance) >= 7)):
            remaining[box][local] = False

    rgb = rgba[..., :3][remaining]
    pale = (rgb.min(axis=1) >= 191) & (np.ptp(rgb, axis=1) <= 64)
    return {
        'separation_pixels': int(np.count_nonzero(seam & (distance > 4))),
        'separation_seam_pixels': int(seam.sum()),
        'separation_rim_only_pixels': int((seam & ~remaining).sum()),
        'separation_artwork_pixels': int(np.count_nonzero(~pale)),
    }


def unverified_deep_cut(rgba, seam, distance):
    if not np.any(seam & (distance > 4)):
        return False
    evidence = separation_details(rgba, seam, distance)
    return evidence['separation_rim_only_pixels'] != evidence['separation_seam_pixels']


def split_translucent_rim_join(rgba, primary, count, typical):
    """Split an opacity trough only when firm pale rims flank the cut."""
    alpha = rgba[..., 3]
    firm, ids = components(primary & (alpha >= 224), round(.45 * typical))
    if len(ids) != count + 1:
        return None
    markers = np.zeros(firm.max() + 1, dtype=np.int32)
    markers[ids] = np.arange(1, len(ids) + 1)
    original, _ = ndi.label(primary, EIGHT)
    if len(np.unique(original[markers[firm] > 0])) != count:
        return None
    try:
        pieces, seam = cut_with_markers(primary, alpha.astype(np.float32), markers[firm])
    except ValueError:
        return None
    if not seam.any() or alpha[seam].max() > 212:
        return None
    rgb = rgba[..., :3]
    rim = (alpha >= 224) & (rgb.min(axis=2) >= 195) & (np.ptp(rgb, axis=2) <= 55)
    neighbors, _ = ndi.label(pieces, EIGHT)
    adjacent = np.unique(neighbors[ndi.binary_dilation(seam, EIGHT)])
    adjacent = adjacent[adjacent != 0]
    if len(adjacent) != 2:
        return None
    boxes = ndi.find_objects(neighbors)
    extent = max(np.ptp(axis) + 1 for axis in np.nonzero(seam))
    shorter_side = min(side.stop - side.start for index in adjacent for side in boxes[index - 1])
    if extent > .25 * shorter_side:
        return None
    for index in adjacent:
        near = ndi.binary_dilation((neighbors == index) & rim, EIGHT, iterations=5)
        if not near[seam].all():
            return None
    return pieces, seam


def split_multiple_pale_joins(rgba, primary, original, count):
    """Return a safe split, if available, and the number of apparent bodies."""
    rgb = rgba[..., :3]
    low, chroma = rgb.min(axis=2), np.ptp(rgb, axis=2)
    alpha = rgba[..., 3]
    edge_paint = ((low >= 225) | ((alpha <= 212) & (low >= 180))) & (chroma <= 45)
    minimum = round(primary.size * .019)
    apparent_count = count
    for shade, closing in ((247, 0), (245, 2)):
        candidate = primary & ~((low >= shade) & (chroma <= 12))
        if closing:
            candidate = ndi.binary_closing(candidate, EIGHT, iterations=closing)
        candidate = ndi.binary_fill_holes(candidate, EIGHT) & primary
        labels, ids = components(candidate, minimum)
        if len(ids) < count + 2:
            continue
        sizes = np.bincount(labels.ravel())[ids]
        if sizes.sum() < .80 * primary.sum() or sizes.min() < .65 * np.median(sizes):
            continue
        markers = np.zeros(labels.max() + 1, dtype=np.int32)
        markers[ids] = np.arange(1, len(ids) + 1)
        seeds = markers[labels]
        if len(np.unique(original[seeds > 0])) != count:
            continue
        apparent_count = max(apparent_count, len(ids))
        opacity = alpha.astype(np.float32)
        # Prefer low alpha. Where the alpha saddle touches a print edge,
        # try routing the seam through the brighter material alongside it.
        for surface in (opacity, opacity + 3 * np.maximum(245 - low.astype(np.float32), 0)):
            try:
                pieces, seam = cut_with_markers(primary, surface, seeds)
            except ValueError:
                continue
            if seam.any() and np.all(edge_paint[seam]):
                return (pieces, seam), len(ids)
    return None, apparent_count


def artwork_seeds(rgba, foreground, minimum, *, rim_join=False):
    """Identify already separated artwork behind old white rims."""
    rgb = rgba[..., :3]
    lightest = rgb.max(axis=2)
    darkest = rgb.min(axis=2)
    chroma = lightest - darkest
    candidates = (
        (~((darkest > 223) & (chroma < 11)), 0),
        ((chroma > 22) | (lightest < 125), 0),
        ((chroma > 22) | (lightest < 125), 3),
        ((chroma > 28) | ((lightest < 145) & (lightest > 25)), 3),
        (~((darkest > 223) & (chroma < 11)), 7),
        ((chroma > 22) | (lightest < 125), 7),
        ((chroma > 28) | ((lightest < 145) & (lightest > 25)), 0),
    )
    if rim_join:
        # Keep ivory paper connected to its ink when finding the bodies
        # on either side of a lighter, more neutral overlapping rim.
        candidates = ((~((darkest >= 242) & (chroma <= 12)), 2),)
    results = []
    for supported, close in candidates:
        body = foreground & supported
        if close:
            body = ndi.binary_closing(body, EIGHT, iterations=close)
        body = ndi.binary_fill_holes(body) & foreground
        labels, ids = components(body, minimum)
        if not 2 <= len(ids) <= 32:
            continue
        sizes = np.bincount(labels.ravel())
        total = sizes[ids].sum()
        if total < foreground.sum() * .52:
            continue
        maximum_ratio = sizes[ids].max() / np.median(sizes[ids])
        if maximum_ratio > 2.35:
            continue
        markers = np.zeros(len(sizes), np.int32)
        markers[ids] = np.arange(1, len(ids) + 1)
        results.append((markers[labels], total))
    return results


def has_independent_bordered_artwork(rgba, labels, ids):
    """Protect stickers whose artwork is already enclosed by its own white rim."""
    if len(ids) < 2:
        return False
    boxes = ndi.find_objects(labels)
    for index in ids:
        box = boxes[index - 1]
        piece = labels[box] == index
        outer = ndi.binary_fill_holes(piece)
        rim = piece & ~ndi.binary_erosion(outer, EIGHT, iterations=4)
        colors = rgba[box]
        if np.all(colors[..., :3][rim] == 255):
            continue
        # A rough alpha fringe may hide a complete rim from the outside.
        # The same artwork-facing test used for stripping can certify it.
        if (strip_uniform_alpha_rim(colors, piece, 24) is piece
                and np.array_equal(strip_white_rim(colors[..., :3], piece, 24), piece)):
            return False
    return True


def has_bordered_plate(rgba, labels, index, box):
    """Recognize a small, solid nameplate with its own die-cut rim."""
    short, long = sorted(side.stop - side.start for side in box)
    if short < .07 * min(labels.shape) or long < 2 * short:
        return False
    piece = labels[box] == index
    core = strip_white_rim(rgba[box][..., :3], piece, 24)
    return core is not piece and core.mean() >= .60


def has_narrow_join(rgba, labels, index, box, seeds, seam, typical):
    """Check for two full-size bodies joined over a short part of their sides."""
    member = labels[box] == index
    local = np.where(member, seeds[box], 0)
    ids, areas = np.unique(local[local > 0], return_counts=True)
    if len(ids) != 2 or areas.min() < .60 * typical or areas.min() < .65 * areas.max():
        return False
    bodies = [np.nonzero(local == seed) for seed in ids]
    join = seam[box] & member
    if not join.any():
        return False
    # The body rectangles can overlap slightly. Their shared side must be
    # long relative to the portions actually touching across the cut.
    for axis in (0, 1):
        first, second = sorted((points[axis].min(), points[axis].max() + 1) for points in bodies)
        cross = [points[1 - axis] for points in bodies]
        shared = min(p.max() for p in cross) - max(p.min() for p in cross) + 1
        shorter = min(np.ptp(p) + 1 for p in cross)
        if (first[1] - second[0] <= .08 * min(first[1] - first[0], second[1] - second[0])
                and shared >= .70 * shorter
                and np.count_nonzero(join.any(axis=axis)) <= .30 * shared):
            rgb = rgba[box][..., :3][join]
            ink = (rgb.min(axis=1) < 191) | (np.ptp(rgb, axis=1) > 64)
            return ink.mean() <= .10
    return False


def recover_open_ribbons(mask, rgb):
    """Recover paper and artwork inside a colored ribbon with an open end."""
    from PIL import Image, ImageDraw

    labels, ids = components(mask, max(100, round(mask.size * .015)))
    sizes = np.bincount(labels.ravel())
    boxes = ndi.find_objects(labels)
    result = mask.copy()
    recovered = 0
    for index in ids:
        box = boxes[index - 1]
        local = labels[box]
        frame = local == index
        if frame.mean() > .45 or min(frame.shape) < 45:
            continue
        chromatic = frame & (np.ptp(rgb[box], axis=2) > 35)
        if chromatic.sum() < .55 * frame.sum():
            continue
        strokes, _ = ndi.label(chromatic, EIGHT)
        stroke_sizes = np.bincount(strokes.ravel())
        longest = stroke_sizes[1:].argmax() + 1
        if stroke_sizes[longest] < .5 * frame.sum():
            continue
        skeleton = skeletonize(np.ascontiguousarray(strokes == longest))
        neighbors = ndi.convolve(skeleton.astype(np.uint8), EIGHT, mode='constant')
        tips = np.argwhere(skeleton & (neighbors == 2))
        if not 2 <= len(tips) <= 16:
            continue
        pairs = sorted((float(np.linalg.norm(a - b)), i, j)
                       for (i, a), (j, b) in combinations(enumerate(tips), 2))
        for length, i, j in pairs:
            if length > .45 * min(frame.shape):
                break
            closure = Image.new('1', frame.shape[::-1])
            ImageDraw.Draw(closure).line([tuple(tips[i][::-1]), tuple(tips[j][::-1])], fill=1, width=3)
            joined = frame | np.asarray(closure)
            filled = ndi.binary_fill_holes(joined)
            interior = filled & ~joined
            if interior.sum() < frame.size * .25:
                continue
            enclosed = np.bincount(local[filled & ~frame], minlength=len(sizes))
            enclosed[0] = 0
            # Recover real, fully enclosed source artwork. Avoid guessing
            # around empty ornaments or swallowing any part of a neighbor.
            if (enclosed.sum() < frame.size * .06 or
                    np.any((enclosed > 0) & (enclosed < sizes))):
                continue
            result[box] |= filled
            recovered += 1
            break
    return result, recovered


def split_baked_dark_gutters(rgba, foreground, options, current_count):
    """Recover separate bodies when old outlines enclose dark sheet gutters."""
    rgb = rgba[..., :3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    matte = (high <= 29) & (chroma <= 15)
    if (foreground & matte).sum() < .025 * foreground.sum():
        return None
    pale = (low >= 185) & (chroma <= 65)
    minimum = round(foreground.size * .019)
    ink = foreground & ((chroma > 23) | ((high > 16) & (high < 170)))
    opened = ndi.binary_fill_holes(ndi.binary_opening(ink, EIGHT)) & foreground
    opened_labels, opened_ids = components(opened, minimum)
    if len(opened_ids) <= current_count:
        return None
    if not options:
        options = artwork_seeds(rgba, foreground, minimum)
    for markers, coverage in options:
        count = int(markers.max())
        if count != len(opened_ids) or coverage < .80 * foreground.sum():
            continue
        matches = []
        for index, box in enumerate(ndi.find_objects(markers), 1):
            piece = markers[box] == index
            overlap = np.bincount(opened_labels[box][piece])
            overlap[0] = 0
            match = int(overlap.argmax())
            if match not in opened_ids or overlap[match] < .80 * piece.sum():
                break
            matches.append(match)
        if len(set(matches)) != count:
            continue
        distance = ndi.distance_transform_edt(markers == 0)
        outside = foreground & (distance > 14)
        if ((outside & matte).sum() < .015 * coverage
                or (outside & ~(matte | pale)).sum() > .007 * coverage):
            continue
        result = markers > 0
        for index, box in enumerate(ndi.find_objects(markers), 1):
            piece = np.pad(markers[box] == index, 3)
            # Restore source ink in small breaks and holes within the new contour.
            filled = ndi.binary_fill_holes(ndi.binary_closing(piece, EIGHT, iterations=3))
            result[box] |= filled[3:-3, 3:-3] & foreground[box]
        if ndi.label(result, EIGHT)[1] == count:
            return result
    return None


def find_silhouettes(rgba, grid=None):
    mask, background = object_mask(rgba)
    recovered = 0
    if background == 'solid' and np.median(rgba[0, :, :3]) > 225:
        mask, recovered = recover_open_ribbons(mask, rgba[..., :3])
    floor = max(36, round(mask.size * .006))
    labels, ids = components(mask, floor)
    sizes = np.bincount(labels.ravel())
    if not ids.size:
        raise ValueError('No sticker artwork found')
    # Below roughly a fifth of the typical body size, fragments should not be
    # counted independently when grouped with substantially larger bodies.
    typical = np.median(np.sort(sizes[ids])[-5:])
    main_ids = ids[sizes[ids] >= max(floor, typical * .23)]
    boxes = ndi.find_objects(labels)
    if background == 'source_alpha':
        plates = [index for index in ids if typical * .12 <= sizes[index] < typical * .23
                  and has_bordered_plate(rgba, labels, index, boxes[index - 1])]
        if plates:
            main_ids = np.sort(np.concatenate((main_ids, plates)))
    median = np.median(sizes[main_ids])
    primary = np.isin(labels, main_ids)
    distance = ndi.distance_transform_edt(primary).astype(np.float32)
    baseline_count = len(main_ids)
    expected = grid[0] * grid[1] if grid else None
    seam = np.zeros_like(primary)
    inferred_split = False
    translucent_join = (split_translucent_rim_join(rgba, primary, baseline_count, median)
                        if grid is None and background == 'source_alpha' else None)
    uneven_sizes = (sizes[main_ids].max() > 1.45 * median or sizes[main_ids].min() < .70 * median)
    multiple_join, apparent_count = None, baseline_count
    if translucent_join is None and grid is None and background == 'source_alpha' and uneven_sizes:
        multiple_join, apparent_count = split_multiple_pale_joins(rgba, primary, labels, baseline_count)
    split_done = ((recovered and expected in (None, baseline_count)) or
                  (background in ('pale_checkerboard', 'near_white_solid') and baseline_count > 1
                   and expected in (None, baseline_count) and sizes[main_ids].max() < 1.65 * median) or
                  (expected is None and background == 'source_alpha'
                   and has_independent_bordered_artwork(rgba, labels, main_ids)))
    oversized = main_ids[sizes[main_ids] >= 1.65 * median] if expected is None and not recovered else []
    irregular = sizes[main_ids].max() > median * 1.45 or sizes[main_ids].min() < median * .43
    spans_layout = any(any((side.stop - side.start) > .75 * extent
                           for side, extent in zip(boxes[index - 1], mask.shape))
                       for index in main_ids)
    search_splits = baseline_count < 4 or irregular or spans_layout or len(ids) > baseline_count or expected
    artwork_options = []
    if translucent_join is not None:
        primary, seam = translucent_join
        split_done = True
    elif multiple_join is not None:
        primary, seam = multiple_join
        split_done = True
    elif len(oversized) or (not split_done and (search_splits or background == 'source_alpha')):
        minimum = max(36, round(mask.size * (.019 if search_splits else .012)))
        options = artwork_seeds(rgba, mask, minimum)
        artwork_options = options
        n_votes = [int(seeds.max()) for seeds, _ in options]
        options.sort(key=lambda item: (n_votes.count(int(item[0].max())), item[1]), reverse=True)
        best_join = None
        for seeds, coverage in options if len(oversized) else ():
            proposed = seeds.max()
            if (proposed <= baseline_count or coverage <= primary.sum() * .64
                    or (background == 'source_alpha' and proposed != baseline_count + 1)):
                continue
            try:
                candidate, candidate_seam = cut_with_markers(primary, distance, np.where(primary, seeds, 0))
            except ValueError:
                continue
            confirmed = sum(has_narrow_join(rgba, labels, index, boxes[index - 1], seeds, candidate_seam, median)
                            for index in oversized)
            if confirmed == proposed - baseline_count and (best_join is None or confirmed > best_join[0]):
                if background == 'source_alpha' and unverified_deep_cut(rgba, candidate_seam, distance):
                    continue
                best_join = confirmed, seeds, candidate, candidate_seam
        if best_join is not None:
            _, seeds, candidate, candidate_seam = best_join
            if background == 'source_alpha':
                primary, seam = candidate, candidate_seam
            else:
                primary = seeds > 0
                inferred_split = True
            split_done = True
        elif len(oversized) and background == 'source_alpha':
            for seeds, coverage in artwork_seeds(rgba, primary, minimum, rim_join=True):
                if seeds.max() != baseline_count + 1 or coverage <= primary.sum() * .64:
                    continue
                try:
                    candidate, cut = cut_with_markers(primary, distance, seeds)
                except ValueError:
                    continue
                if not any(has_narrow_join(rgba, labels, index, boxes[index - 1], seeds, cut, median)
                           for index in oversized):
                    continue
                verified = separation_details(rgba, cut, distance)
                if verified['separation_rim_only_pixels'] == verified['separation_seam_pixels']:
                    primary, seam, split_done = candidate, cut, True
                    break
        if split_done:
            options = []
        for seeds, coverage in options:
            n = int(seeds.max())
            if expected is not None and n != expected:
                continue
            if expected is None and n == baseline_count:
                continue
            if expected is None and n < baseline_count and n_votes.count(n) < 2:
                continue
            # On a light matte, color-only silhouettes can erase whole
            # cream panels. Keep the background mask if the seeds disagree.
            if (background in ('pale_checkerboard', 'near_white_solid')
                    and expected is None and coverage < .94 * primary.sum()):
                continue
            # Let genuinely transparent input retain the original RGB and alpha.
            # On opaque sheets, seeds also exclude baked gray tiles and old rims.
            if background != 'source_alpha':
                colored = seeds > 0
                if coverage > primary.sum() * .64:
                    primary = colored
                    inferred_split = n > baseline_count
                    split_done = True
                    break
            elif n > baseline_count:
                if len(np.unique(labels[primary & (seeds > 0)])) < baseline_count:
                    continue
                try:
                    candidate, candidate_seam = cut_with_markers(primary, distance, np.where(primary, seeds, 0))
                except ValueError:
                    continue
                if expected is None and unverified_deep_cut(rgba, candidate_seam, distance):
                    continue
                if not search_splits:
                    # A title plate can touch a full-size sticker while their
                    # combined bounding box still looks like one ordinary tile.
                    if n != baseline_count + 1:
                        continue
                    parts, _ = ndi.label(candidate, EIGHT)
                    part_sizes = np.bincount(parts.ravel())
                    found_plate = any(typical * .12 <= part_sizes[index] < typical * .30
                                      and has_bordered_plate(rgba, parts, index, box)
                                      for index, box in enumerate(ndi.find_objects(parts), 1))
                    if not found_plate or not has_independent_bordered_artwork(rgba, parts, range(1, n + 1)):
                        continue
                    cut_details = separation_details(rgba, candidate_seam, distance)
                    if cut_details['separation_artwork_pixels'] > .05 * cut_details['separation_seam_pixels']:
                        continue
                primary, seam = candidate, candidate_seam
                split_done = True
                break

    if not split_done and (expected is None or baseline_count != expected):
        best = None
        min_body = max(30, round(mask.size * .012))
        for depth in (5, 9, 14, 21, 29, 38, 46):
            seeds, seed_ids = components(distance > depth, min_body)
            n = len(seed_ids)
            if n <= baseline_count or (expected is not None and n != expected):
                continue
            if len(np.unique(labels[np.isin(seeds, seed_ids)])) < baseline_count:
                continue
            points = np.zeros(mask.shape, np.int32)
            for marker, seed in enumerate(seed_ids, 1):
                points[seeds == seed] = marker
            try:
                candidate, candidate_seam = cut_with_markers(primary, distance, points)
            except ValueError:
                continue
            # Without layout evidence, a deep cut needs substantial bodies
            # on both sides and a neck thin relative to the canvas.
            allowance = max(24, round(mask.size * .00025))
            deep = np.count_nonzero(candidate_seam & (distance > 4))
            if (expected is None and background == 'source_alpha'
                    and unverified_deep_cut(rgba, candidate_seam, distance)):
                continue
            if deep <= allowance or expected == n:
                best = candidate, candidate_seam
                break
        if best is None and expected is not None and baseline_count != expected:
            if baseline_count > expected:
                raise ValueError(f'Found {baseline_count} silhouettes but grid specifies {expected}')
            best = cut_with_markers(primary, distance, grid_markers(distance, grid))
        if best is not None:
            primary, seam = best
    removed_dark_gutters = False
    labels, count = ndi.label(primary, EIGHT)
    if grid is None:
        restored = split_baked_dark_gutters(rgba, mask, artwork_options, count)
        if restored is not None:
            labels, count = ndi.label(restored, EIGHT)
            seam[:] = False
            inferred_split = True
            removed_dark_gutters = True
    core = np.zeros(mask.shape, bool)
    for i, box in enumerate(ndi.find_objects(labels), 1):
        piece = labels[box] == i
        if background != 'source_alpha':
            piece = ndi.binary_fill_holes(piece)
        core[box] |= piece & (rgba[box][..., 3] > 0)
    details = {'background': background, 'sticker_count': count,
               'segmentation': 'silhouette_components', 'separation_inferred_gap': inferred_split,
               **separation_details(rgba, seam, distance)}
    if translucent_join is not None:
        details['separation_rim_only_pixels'] = details['separation_seam_pixels']
        details['separation_artwork_pixels'] = 0
    if multiple_join is not None:
        details['separation_needs_review'] = True
    elif background == 'source_alpha' and grid is None and translucent_join is None and uneven_sizes:
        _, firm_ids = components(primary & (rgba[..., 3] >= 224), round(.30 * median))
        apparent_count = max(apparent_count, len(firm_ids))
        if apparent_count > count:
            details['apparent_sticker_count'] = apparent_count
    if recovered:
        details['reconstructed_pale_contours'] = True
        details['recovered_open_ribbons'] = recovered
    if removed_dark_gutters:
        details['removed_baked_dark_gutters'] = True
    return core, details, mask


def anchor_owners(mask, anchors, supports=()):
    """Associate foreground with operator-marked sticker centers."""
    height, width = mask.shape
    distance = ndi.distance_transform_edt(mask).astype(np.float32)
    markers = np.zeros(mask.shape, np.int32)
    source_labels, _ = ndi.label(mask, EIGHT)
    component_sizes = np.bincount(source_labels.ravel())
    # Seek an interior pixel close to each mark, including when the mark lands
    # on a hole or an already missing section of artwork.
    radius = max(8, round(min(height, width) * .09))
    for index, (fx, fy) in enumerate(anchors, 1):
        y, x = round(fy * (height - 1)), round(fx * (width - 1))
        top, left = max(0, y - radius), max(0, x - radius)
        region = np.s_[top:min(height, y + radius + 1), left:min(width, x + radius + 1)]
        yy, xx = np.ogrid[region[0].start:region[0].stop, region[1].start:region[1].stop]
        cost = (yy - y) ** 2 + (xx - x) ** 2
        local = distance[region]
        support = np.minimum(18, np.sqrt(component_sizes[source_labels[region]]) / 8)
        score = np.where((local > 0) & (markers[region] == 0),
                         np.minimum(local, radius / 2) + support - .008 * cost, -np.inf)
        row, col = np.unravel_index(score.argmax(), score.shape)
        if not np.isfinite(score[row, col]):
            raise ValueError(f'No foreground near anchor {index}')
        markers[top + row, left + col] = index
    best = None
    for support, _ in supports:
        assignment = np.zeros(int(support.max()) + 1, dtype=np.int32)
        ys, xs = np.where(markers > 0)
        _, nearest = ndi.distance_transform_edt(support == 0, return_indices=True)
        selected = support[tuple(nearest[:, ys, xs])]
        if len(np.unique(selected)) != len(anchors) or not selected.all():
            continue
        assignment[selected] = markers[ys, xs]
        chosen = assignment[support]
        fraction = np.count_nonzero(chosen) / mask.sum()
        if fraction >= .76 and (best is None or fraction > best[0]):
            best = fraction, chosen
    if best is not None:
        # The broad color-supported cores set the watershed basins, so a
        # strong dark outline or white rim no longer attracts a long seam.
        markers = best[1]
    labels = watershed(-distance, markers, mask=mask, connectivity=EIGHT)
    seam = np.zeros_like(mask)
    for first, second in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        seam[first] |= (labels[first] > 0) & (labels[second] > 0) & (labels[first] != labels[second])
    return labels, seam, distance


def attach_fragments(rgba, mask, owners, background, guided=False):
    """Allocate detached source fragments to the nearest retained silhouette."""
    distances, indices = ndi.distance_transform_edt(owners == 0, return_indices=True)
    labels, _ = ndi.label(mask, EIGHT)
    bonded = set(np.unique(labels[owners > 0]))
    from_alpha = background == 'source_alpha'
    limit = round(min(mask.shape) * (.15 if from_alpha or guided else .06))
    for index, region in enumerate(ndi.find_objects(labels), 1):
        if index in bonded:
            continue
        fragment = labels[region] == index
        if fragment.sum() < 12:
            continue
        ys, xs = np.where(fragment)
        ys += region[0].start
        xs += region[1].start
        closest = int(distances[ys, xs].argmin())
        y, x = ys[closest], xs[closest]
        separation = distances[y, x]
        if separation > limit:
            continue
        if background == 'pale_checkerboard':
            rgb = rgba[region][..., :3][fragment]
            ink = (rgb.max(axis=1) < 187) | (np.ptp(rgb, axis=1) > 20)
            if len(rgb) < 70 or separation > 24 or ink.mean() < .75:
                continue
        if from_alpha and not guided:
            pixels = rgba[region][fragment]
            washed_out = (pixels[:, :3].min(axis=1) >= 200) & (np.ptp(pixels[:, :3], axis=1) <= 50)
            narrow = min(fragment.shape) <= 4
            small = len(pixels) < 36
            if washed_out.mean() >= .85 and ((separation >= 8 and (narrow or small))
                                              or np.median(pixels[:, 3]) < 180):
                continue
        if not from_alpha and separation > 10:
            rgb = rgba[region][..., :3][fragment]
            evidence = (rgb.max(axis=1) < 187) | (np.ptp(rgb, axis=1) > 20)
            if evidence.mean() < .20:
                continue
        owner = owners[tuple(indices[:, y, x])]
        owners[region][fragment] = owner
    return owners


def connected_tiles(owners):
    """Join detached artwork with short white connectors in each sticker tile."""
    from PIL import Image, ImageDraw

    tiles = []
    bridged = pixels = 0
    for index, region in enumerate(ndi.find_objects(owners), 1):
        if region is None:
            raise ValueError(f'No artwork assigned to sticker {index}')
        artwork = owners[region] == index
        local, count = ndi.label(artwork, EIGHT)
        bridge = np.zeros_like(artwork)
        if count > 1:
            areas = np.bincount(local.ravel())
            linked = local == areas[1:].argmax() + 1
            available = artwork & ~linked
            while available.any():
                distances, indices = ndi.distance_transform_edt(~linked, return_indices=True)
                ys, xs = np.where(available)
                closest = int(distances[ys, xs].argmin())
                y, x = ys[closest], xs[closest]
                target_y, target_x = indices[:, y, x]
                canvas = Image.fromarray(bridge)
                ImageDraw.Draw(canvas).line(
                    [(int(x), int(y)), (int(target_x), int(target_y))], fill=1, width=3
                )
                remaining = local == local[y, x]
                bridge = np.asarray(canvas).copy()
                linked |= bridge | remaining
                available &= ~remaining
                bridged += 1
            bridge &= ~artwork
            pixels += int(bridge.sum())
        tiles.append((region, artwork, bridge))
    return tiles, bridged, pixels


def trim_dark_join(rgba, mask, owners):
    """Trim a near-black patch only when it spans more than one guided sticker."""
    dark = (rgba[..., :3].max(axis=2) < 22) & mask
    pieces, _ = ndi.label(dark, EIGHT)
    removed = 0
    for index, box in enumerate(ndi.find_objects(pieces), 1):
        part = pieces[box] == index
        area = int(part.sum())
        if area < max(100, mask.size // 1050):
            continue
        present = np.bincount(owners[box][part])
        if np.count_nonzero(present[1:] > max(80, area * .035)) >= 2:
            y, x = box
            region = np.s_[max(0, y.start - 8):y.stop + 8, max(0, x.start - 8):x.stop + 8]
            patch = pieces[region] == index
            halo = ndi.binary_dilation(patch, EIGHT, iterations=8)
            neutral = np.ptp(rgba[region][..., :3], axis=2) < 19
            trim = halo & (patch | neutral) & (owners[region] > 0)
            owners[region][trim] = 0
            removed += int(trim.sum())
    return removed


def fill_checker_gaps(rgba, owners):
    """Recover original pale pixels in short breaks along guided contours."""
    colors = rgba[..., :3]
    pale = (colors.min(axis=2) >= 187) & (np.ptp(colors, axis=2) <= 51)
    radius = min(17, max(3, round(min(owners.shape) * .018)))
    height, width = owners.shape
    for index, box in enumerate(ndi.find_objects(owners), 1):
        y, x = box
        region = np.s_[max(0, y.start - radius):min(height, y.stop + radius),
                       max(0, x.start - radius):min(width, x.stop + radius)]
        part = owners[region] == index
        padded = np.pad(part, radius)
        closed = ndi.binary_closing(padded, EIGHT, iterations=radius)
        enclosed = ndi.binary_fill_holes(closed)[radius:-radius, radius:-radius]
        neighbors = (owners[region] > 0) & ~part
        blocked = ndi.binary_dilation(neighbors, EIGHT, iterations=3)
        restored = enclosed & pale[region] & ~blocked & (rgba[region][..., 3] > 0) & (owners[region] == 0)
        owners[region][restored] = index


def preserve_opaque_split_artwork(rgb, foreground, owners):
    """Use accepted color silhouettes as markers when they omit interior ink."""
    labels, _ = ndi.label(foreground, EIGHT)
    sizes = np.bincount(labels.ravel())
    seeded = np.bincount(labels[owners > 0], minlength=len(sizes))
    supported = seeded >= .80 * sizes
    supported[0] = False
    domain = supported[labels]
    missing = domain & (owners == 0)
    ink = (rgb.min(axis=2) < 191) | (np.ptp(rgb, axis=2) > 64)
    interior = ndi.binary_erosion(domain, EIGHT, iterations=4)
    if np.count_nonzero(missing & ink & interior) < max(150, round(.002 * domain.sum())):
        return owners, 0

    # Keep touching pixels assigned to one sticker or the other. Layout
    # creates the transparent gutter between the resulting independent tiles.
    domain |= owners > 0
    distance = ndi.distance_transform_edt(domain)
    restored = watershed(-distance, owners, mask=domain, connectivity=EIGHT)
    return restored, int(np.count_nonzero(missing & (restored > 0)))


def trim_joined_rim_residue(rgba, core, width):
    """Drop shallow edge residue unsupported by the opaque artwork contour."""
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    solid = core & (alpha >= 215) & ((low < 215) | (chroma > 22))
    labels, count = ndi.label(ndi.binary_opening(solid, EIGHT), EIGHT)
    if not count:
        return core
    sizes = np.bincount(labels.ravel())
    body = ndi.binary_fill_holes(labels == sizes[1:].argmax() + 1)
    depth = ndi.distance_transform_cdt(np.pad(ndi.binary_fill_holes(core), 1),
                                      metric='chessboard')[1:-1, 1:-1]
    candidate = core & (ndi.binary_dilation(body, EIGHT) | (depth > min(8, width)))
    removed = core & ~candidate
    weak = alpha < 215
    ink = (low < 190) & ((high < 170) | (chroma > 35))
    if (np.count_nonzero(removed & weak) < 64 or removed.sum() > .015 * core.sum()
            or (removed & ink & ~weak).any() or ndi.label(candidate, EIGHT)[1] != 1):
        return core
    return candidate


def strip_white_rim_over_dark_keyline(rgb, mask, width, core):
    """Recover a narrow, off-white rim backed by a continuous dark keyline."""
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    pale = (low >= 230) & (high - low <= 22)
    if not (core & pale).any():
        return core
    candidate = _strip_rim_mask(pale, mask, width)
    if candidate is mask or (candidate & ~core).any():
        return core
    edge = candidate & ~ndi.binary_erosion(candidate, EIGHT, border_value=0)
    # A few pale flecks do not justify redrawing an otherwise finished rim.
    if np.count_nonzero(core & ~candidate) < .18 * edge.sum():
        return core
    inset = ndi.binary_erosion(candidate, EIGHT)
    inner_edge = inset & ~ndi.binary_erosion(inset, EIGHT)
    # The transition into the keyline can be antialiased. Check both
    # layers so an exposed cream panel alone cannot qualify as rim.
    if (np.count_nonzero(edge & (high < 190)) < .65 * edge.sum()
            or not inner_edge.any()
            or np.count_nonzero(inner_edge & (high < 160)) < .85 * inner_edge.sum()):
        return core
    return candidate


def strip_layered_rim(rgba, mask, width, *, warm_paper=False):
    """Recover artwork inside an old pale cut band and classify its residue."""
    if width < 6:
        return mask, False
    from border_polish import rim_widths

    rgb, alpha = rgba[..., :3], rgba[..., 3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    pale = (low >= 210) & (chroma <= 45)
    warm = rgb[..., 0].astype(np.int16) - rgb[..., 2] >= 12
    if warm_paper:
        cream_pixels = (low >= 190) & (high >= 230) & (chroma <= 65) & warm
        if not (mask & cream_pixels & ~pale).any():
            return mask, False
        pale |= cream_pixels
    # The inner pale band isolates the ink line from the broad sticker body.
    # Opening breaks thin contacts before picking the body.
    ink = np.pad(mask & ~pale, 2)
    labels, count = ndi.label(ndi.binary_opening(ink, EIGHT), EIGHT)
    if not count:
        return mask, False
    areas = np.bincount(labels.ravel())
    body = ndi.binary_fill_holes(labels == areas[1:].argmax() + 1, EIGHT)
    core = mask & ndi.binary_fill_holes(ndi.binary_dilation(body, EIGHT) & ink, EIGHT)[2:-2, 2:-2]
    if core.sum() < .84 * mask.sum() or ndi.label(core, EIGHT)[1] != 1:
        return mask, False
    edge = core & ~ndi.binary_erosion(core, EIGHT)
    dark_edge = np.mean(high[edge] < 180)
    contrasting_edge = np.mean((high[edge] < 180) | (chroma[edge] >= 65))
    if contrasting_edge < .40:
        return mask, False
    distance = ndi.distance_transform_edt(~core)
    if width < 24 and (mask & (distance > width)).any():
        return mask, False
    collar = (distance > 0) & (distance <= 2)
    if not collar.any():
        return mask, False
    pale_collar = np.mean((pale & (alpha >= 32))[collar])
    if pale_collar < .90:
        return mask, False
    solid = mask & ~core & (alpha >= 192)
    if not solid.any():
        return mask, False
    pale_share = pale[solid].mean()
    if pale_share < .74:
        return mask, False
    # Allow a few more colored flecks when both the band and its inner
    # boundary are almost entirely pale, as on a duplicated print contour.
    fleck_limit = .04 if pale_collar >= .985 and pale_share >= .98 else .025
    if np.count_nonzero(solid & ~pale & (chroma > 45)) > fleck_limit * edge.sum():
        return mask, False
    widths = rim_widths(np.pad(np.where(mask, alpha, 0), 1), np.pad(core, 1))
    if not len(widths):
        return mask, False
    typical_width, broad_width, peak_width = np.percentile(widths, [50, 95, 99])
    if typical_width > width:
        return mask, False
    # A cream band may still occupy much of the original rim beneath a
    # successful white overlay. Require a nearly closed pale/dark boundary.
    minimum_pale = .93 if warm_paper else .94
    cream = (typical_width >= 3 and pale_share >= minimum_pale and pale_collar >= .96
             and dark_edge >= .60
             and np.mean((pale & warm)[solid]) >= .25)
    if warm_paper:
        return (core, True) if cream else (mask, False)
    extra_ink = solid & (high < 210) & (distance >= 3)
    # An interior pale band plus exterior ink identifies the extra outline.
    # A mostly pale tail can also extend beyond an otherwise ordinary rim.
    uneven = broad_width > max(10, typical_width + 4)
    burrs = pale_share >= .94 and peak_width >= max(9, typical_width + 4)
    solid_band = typical_width >= 10 and pale_share >= .98 and pale_collar >= .985
    if dark_edge < .40 and not solid_band:
        return mask, False
    if not (cream or uneven or burrs or solid_band or np.count_nonzero(extra_ink) >= .14 * edge.sum()):
        return mask, False
    return core, cream


def strip_even_cream_rim(rgba, mask, width):
    """Trace a cream cut band where a colored ribbon meets the artwork edge."""
    if width < 7:
        return mask
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    warm = (low >= 188) & (high >= 230) & (chroma <= 66)
    warm &= rgb[..., 0].astype(np.int16) - rgb[..., 2] >= 12
    pad = 2
    outline = np.pad(mask, pad)
    exterior = outline & ~ndi.binary_erosion(outline, EIGHT)
    strong = mask & (alpha >= 175) & ((low < 176) | (chroma >= 70))
    ink = ndi.binary_opening(np.pad(strong, pad), EIGHT, iterations=2)
    if not ink.any():
        return mask
    body = ndi.binary_fill_holes(ink, EIGHT)
    distance = ndi.distance_transform_edt(~body)
    shallow, typical, deep = np.percentile(distance[exterior], [15, 50, 85])
    if not 7 <= typical <= width or shallow < .78 * typical or deep > 1.35 * typical:
        return mask

    # Use the measured inset where the cream artwork meets identical paper.
    # Keep the broad printed detail even where it crosses the inset.
    depth = ndi.distance_transform_edt(outline)
    limit = min(width, round(typical + .5))
    inset = ndi.gaussian_filter(depth, 1)
    candidate = outline & ((inset > limit) | (distance <= 1.7))
    labels, _ = ndi.label(candidate, EIGHT)
    sizes = np.bincount(labels.ravel())
    if len(sizes) == 1:
        return mask
    kept = labels == sizes[1:].argmax() + 1
    if (ink & ~kept).any() or kept.sum() < .84 * mask.sum():
        return mask
    core = kept[pad:-pad, pad:-pad]
    removed = mask & ~core
    solid = removed & (alpha >= 192)
    if not solid.any() or (removed & (depth[pad:-pad, pad:-pad] > width)).any():
        return mask
    white = (low >= 230) & (chroma < 24)
    if warm[solid].mean() < .40 or (warm | white)[solid].mean() < .82:
        return mask
    # The older white overlay can bridge a tight recess between ribbons.
    # Require white residue inside each recess before extending the trim.
    ink_distance = distance[pad:-pad, pad:-pad]
    extra = core & (ink_distance > 1.7)
    if 0 < extra.sum() <= .015 * mask.sum() and ink_distance[extra].max() <= width:
        labels, _ = ndi.label(extra, EIGHT)
        sizes = np.bincount(labels.ravel())
        pale_extra = (low >= 180) & (high >= 225) & (chroma <= 65)
        pale_counts = np.bincount(labels[pale_extra], minlength=len(sizes))
        white_counts = np.bincount(labels[white], minlength=len(sizes))
        residue = (pale_counts >= .90 * sizes) & (white_counts >= .10 * sizes)
        residue[0] = False
        refined = core & ~residue[labels]
        if ndi.label(refined, EIGHT)[1] == 1:
            return refined
    return core


def exterior_rim_only(original, core, width):
    """Reject a proposed cut that opens a hole or reaches into the sticker body."""
    if core is original:
        return original
    envelope = ndi.binary_fill_holes(np.pad(original, 1), EIGHT)
    interior = ndi.binary_erosion(envelope, EIGHT, iterations=width)[1:-1, 1:-1]
    if np.any(original & ~core & (interior | ndi.binary_fill_holes(core, EIGHT))):
        return original
    return core


def strip_sampled_white_rim(rgb, mask, width):
    """Follow the measured rim color within a consistent band of exterior pixels."""
    depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    edge = depth == 1
    # Sample one pixel inside the outline to avoid mixing the swatch with
    # transparent antialiasing on the outermost row.
    sample = (depth > 1) & (depth <= 2)
    if sample.sum() < 24:
        return mask
    low = rgb.min(axis=2)
    chroma = np.ptp(rgb, axis=2)
    lower, swatch = np.percentile(low[sample], [10, 50])
    if swatch < 243:
        return mask
    white = (low >= max(swatch - 2, lower)) & (chroma <= 8)
    if white[sample].mean() < .90:
        return mask
    artwork = mask & ~white
    paper = artwork & (low >= 240) & (chroma <= 14)
    # The other shade must extend into the artwork. A second thin, pale
    # perimeter band alone should still go through the layered-rim detector.
    seed = paper & (depth > width)
    if not seed.any():
        return mask
    distance = ndi.distance_transform_edt(~artwork)
    thin, typical, thick, tail = np.percentile(distance[edge], [10, 50, 90, 98])
    if (not 2 <= typical <= width or thin < max(1, .55 * typical)
            or thick > 1.45 * typical or tail > max(thick + 3, 1.65 * typical)):
        return mask
    # The color transition sets the cut line. The measured width only stops
    # the flood if similarly colored artwork touches the rim.
    # A narrow notch can sit farther from the outside than the nearest
    # shoulder of the artwork. Allow extra depth only close to the print.
    reach = min(width, max(thick + 2, 2 * typical + 2))
    band = mask & white & (depth <= reach) & (distance <= thick + 2)
    rim = ndi.binary_propagation(edge & band, structure=EIGHT, mask=band)
    core = mask & ~rim
    if not rim.any() or ndi.label(core, EIGHT)[1] != 1:
        return mask
    panel = ndi.binary_propagation(seed, structure=EIGHT, mask=paper)
    inner_edge = ndi.binary_dilation(rim, EIGHT) & core
    if np.count_nonzero(inner_edge & panel) < .08 * inner_edge.sum():
        return mask
    return exterior_rim_only(mask, core, width)


def strip_to_printed_keyline(rgb, mask, width):
    """Use a closed printed contour only when a distinct pale rim surrounds it."""
    high = rgb.max(axis=2)
    low = rgb.min(axis=2)
    chroma = high - low
    depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    ink = mask & ((high <= 135) | (chroma >= 65)) & (depth <= width)
    if ink.sum() < 40:
        return mask
    closed = ndi.binary_closing(np.pad(ink, 2), EIGHT, iterations=2)[2:-2, 2:-2]
    enclosed = ndi.binary_fill_holes(closed, EIGHT) & mask
    if enclosed.sum() < .78 * mask.sum():
        return mask
    core = mask & ndi.binary_dilation(enclosed, EIGHT)
    rim = mask & ~core
    if not rim.any() or ndi.label(core, EIGHT)[1] != 1:
        return mask
    pale = (low >= 185) & (high >= 221) & (chroma <= 45)
    edge = (depth == 1) & pale
    if edge.sum() < 40:
        return mask
    distance = ndi.distance_transform_edt(~enclosed)
    thin, typical, thick = np.percentile(distance[edge], [10, 50, 90])
    if not 2 <= thin <= typical <= width or typical < 4 or thick > 1.6 * typical:
        return mask
    swatch = (depth > 2) & (depth <= 4) & rim
    if not swatch.any() or pale[rim].mean() < .90 or pale[swatch].mean() < .90:
        return mask
    exterior_ink = (chroma > 45) | (high < 135)
    if np.any(rim & exterior_ink):
        return mask
    return exterior_rim_only(mask, core, width)


def strip_partial_pale_rim(rgb, mask, width):
    """Follow only the sides with a coherent pale band outside the print."""
    from border_polish import straight_keyline

    width = min(width, 18)
    if width < 4 or min(mask.shape) < 55:
        return mask
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    pale = (low >= 192) & (high >= 208) & (chroma <= 30)
    dark = high < 165
    colored = chroma >= 65
    strong = dark | colored
    color_panel = ndi.binary_opening(colored & mask, EIGHT, iterations=4)
    interior = ndi.binary_erosion(np.pad(mask, 1), EIGHT, iterations=width)[1:-1, 1:-1]
    paper_counts = np.bincount(low[interior & pale], minlength=256)
    abundant_paper = np.convolve(paper_counts, np.ones(5), mode='same') > .035 * interior.sum()
    cut = np.zeros_like(mask)
    for side in range(4):
        part = np.rot90(mask, side)
        rows = np.arange(part.shape[0])
        x = np.arange(part.shape[1])
        edge = np.max(np.where(part, x, -1), axis=1)
        steps = np.arange(width + 10)
        positions = edge[:, None] - steps
        cols = np.maximum(0, positions)
        on_sticker = (positions >= 0) & part[rows[:, None], cols]
        light = np.rot90(pale, side)[rows[:, None], cols]
        print_ink = np.rot90(strong, side)[rows[:, None], cols]
        line, trace = straight_keyline(part, np.rot90(pale, side), np.rot90(dark, side), edge)
        confirmed = np.rot90(color_panel, side)[rows[:, None], cols]
        confirmed |= print_ink & trace[:, None] & (abs(cols - line) <= 2)
        # Faint remnants of the baked matte can color the outermost pixel.
        # The inner part of the band must still be consistently pale.
        broken = ~on_sticker | ~light
        broken[:, 0] = ~on_sticker[:, 0] | print_ink[:, 0]
        thickness = np.argmax(broken, axis=1)
        depth = np.clip(thickness, 1, width)
        leads = np.minimum(depth[:, None] + np.arange(4), len(steps) - 1)
        has_print = np.any(np.take_along_axis(confirmed & on_sticker, leads, axis=1), axis=1)
        swatches = np.rot90(low, side)[rows[:, None], cols].astype(np.int16)
        rim_shade = np.median(np.take_along_axis(swatches, np.maximum(1, depth[:, None] - [2, 3, 4]), axis=1), axis=1)
        inner_shade = np.median(np.take_along_axis(swatches, depth[:, None] + [5, 6, 7], axis=1), axis=1)
        distinct = abs(rim_shade - inner_shade) >= 3
        # Interior ink can sit very close to the edge of unbordered paper.
        # Reject the band if the same shade continues into nearby artwork.
        samples = edge[:, None] - (width + np.arange(3, 56))
        safe_cols = np.maximum(0, samples)
        paper = part[rows[:, None], safe_cols] & (samples >= 0)
        tones = np.rot90(low, side)[rows[:, None], safe_cols]
        same_paper = paper & (abs(tones - rim_shade[:, None]) <= 2)
        consistent_paper = ndi.uniform_filter1d(same_paper.mean(axis=1), size=41) >= .13
        consistent_paper |= abundant_paper[rim_shade.astype(np.intp)]
        plausible = (thickness >= 4) & (thickness <= width) & has_print
        plausible &= ~consistent_paper
        valid = plausible & distinct
        typical = ndi.median_filter(thickness, size=9)
        valid &= abs(thickness - typical) <= 2
        support = ndi.uniform_filter1d(valid.astype(float), size=11) >= .72
        labels, _ = ndi.label(valid & support)
        lengths = np.bincount(labels)
        accepted = (labels != 0) & (lengths[labels] >= 15)
        between = ndi.binary_closing(accepted, np.ones(17, dtype=bool))
        accepted |= between & plausible & (abs(thickness - typical) <= 3)
        trim = part & (x > (edge - thickness)[:, None]) & accepted[:, None]
        cut |= np.rot90(trim, -side)
    core = mask & ~cut
    if cut.sum() < 60:
        return mask
    labels, count = ndi.label(core, EIGHT)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        body = labels == (sizes[1:].argmax() + 1)
        flakes = core & ~body
        if (flakes & strong).any() or flakes.sum() > .004 * mask.sum():
            return mask
        core = body
    from border_polish import pale_edge_ridges

    # A small remnant can straddle a verified scan and its uncut neighbor.
    # Clear pale ridges there without revisiting other sides of the sticker.
    nearby = ndi.binary_dilation(mask & ~core, EIGHT, iterations=6)
    opaque = (core * 255).astype(np.uint8)
    tile = np.dstack((rgb, opaque))
    for residue in (pale_edge_ridges(tile, tabs_only=True), pale_edge_ridges(tile) & nearby):
        refined = core & ~(residue & ~strong)
        if ndi.label(refined, EIGHT)[1] == 1:
            core = refined
    return exterior_rim_only(mask, core, width)


def strip_neutral_rim_from_tinted_paper(rgb, mask, width):
    """Follow a continuous tinted panel when an uneven neutral rim surrounds it."""
    if width < 8:
        return mask
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    paper = (low >= 210) & (chroma >= 13)
    if np.count_nonzero(paper & mask) < .20 * mask.sum():
        return mask
    print_pixels = mask & ((chroma >= 13) | (high <= 112))
    closed = ndi.binary_closing(np.pad(print_pixels, 1), EIGHT)[1:-1, 1:-1]
    labels, count = ndi.label(closed, EIGHT)
    if count == 0:
        return mask
    body = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    core = ndi.binary_fill_holes(body, EIGHT) & mask
    rim = mask & ~core
    if not .85 * mask.sum() <= core.sum() <= .96 * mask.sum():
        return mask
    inner = core & ~ndi.binary_erosion(core, EIGHT)
    neutral = (low >= 190) & (chroma <= 25)
    if paper[inner].mean() < .35 or neutral[rim].mean() < .92:
        return mask
    if np.any(rim & ((high <= 112) | (chroma > 28))):
        return mask
    edge = mask & ~ndi.binary_erosion(mask, EIGHT, border_value=0)
    thin, typical, thick = np.percentile(ndi.distance_transform_edt(~core)[edge], [10, 50, 90])
    if not 4 <= typical <= width or thick - thin < 7:
        return mask
    return exterior_rim_only(mask, core, width)


def strip_uniform_alpha_rim(rgba, mask, width):
    """Measure a continuous rim along a transparent source contour."""
    if width < 4 or min(mask.shape) < 55:
        return mask
    alpha = rgba[..., 3]
    rgb = rgba[..., :3]
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    # Use the outer silhouette for depth so a hole in the artwork cannot
    # be mistaken for a second rim.
    filled = ndi.binary_fill_holes(np.pad(mask, 1), EIGHT)
    distance = ndi.distance_transform_edt(filled)[1:-1, 1:-1]
    bands = distance.astype(np.intp)
    pale = (low >= 218) & (chroma <= 22)
    ink = (high < 188) | (chroma >= 48)
    shell = mask & (bands >= 2) & (bands <= width + 2)
    depths = bands[shell]
    counts = np.bincount(depths, minlength=width + 3)
    light = np.bincount(depths, weights=pale[shell], minlength=len(counts)) / np.maximum(counts, 1)
    dark = np.bincount(depths, weights=ink[shell], minlength=len(counts)) / np.maximum(counts, 1)
    # Find the first coherent transition into colored print, then use
    # that depth around the pale stretches of the same continuous rim.
    # A one-pixel antialiasing band can split the transition over two
    # distances, particularly around a curved pale panel.
    edges = np.arange(5, width + 2)
    candidates = edges[((dark[edges] - dark[edges - 2]) >= .28)
                       & (dark[edges] >= .28) & (counts[edges] >= 40)]
    candidates = [edge for edge in candidates
                  if light[2:edge - 1].min() >= .90 and dark[2:edge - 1].max() <= .04]
    if not len(candidates):
        # Ivory artwork can meet the rim along most of the contour. Look
        # for the bright neutral band ending at a common depth even when
        # the ink only reaches a short part of the edge.
        white = (low >= 247) & (chroma <= 8)
        coverage = np.bincount(depths, weights=white[shell], minlength=len(counts))
        coverage /= np.maximum(counts, 1)
        ends = ((coverage[edges] <= .65) & (counts[edges] >= 40)
                & (coverage[np.minimum(edges + 2, width + 2)] <= .18))
        pale_edges = edges[ends & (coverage[edges - 2] >= .87)]
        if not len(pale_edges) or coverage[2:pale_edges[0] - 1].min() < .87:
            # A shaded line can lower one sample just before the rim ends.
            # Require bright layers on both sides of that dip.
            pale_edges = edges[ends & (coverage[edges - 3] >= .87)
                               & (coverage[edges - 2] >= .80) & (coverage[edges - 2] < .87)
                               & (coverage[edges - 1] >= .87)]
            if not len(pale_edges) or coverage[2:pale_edges[0] - 2].min() < .87:
                return mask
        candidates = pale_edges
    edge = int(candidates[0])
    if light[2:edge - 1].min() < .90 or dark[2:edge - 1].max() > .04:
        return mask
    # A continuous pale collar must also be present locally. A global
    # histogram alone could conceal a bare, deliberately colored side.
    collar = mask & (distance >= 2) & (distance < edge - 1)
    # Canonical opaque borders already have a more precise color-based
    # path. This fallback uses the continuous alpha contour when the
    # original rim is lightly translucent throughout.
    if np.mean((alpha[collar] >= 192) & (alpha[collar] < 255)) < .70:
        return mask
    gaps = ndi.binary_opening(collar & ~pale, EIGHT)
    allowance = .005 * collar.sum()
    if gaps.sum() > allowance:
        return mask
    swatch = np.median(rgb[collar & (distance >= 3)], axis=0)
    shade_delta = np.max(abs(rgb - swatch), axis=2)
    different_paper = collar & (distance >= 3) & pale & (shade_delta >= 11)
    if np.any(ndi.binary_opening(different_paper, np.ones((5, 5), dtype=bool))):
        return mask
    removable = mask & (distance < edge)
    strong_print = (alpha >= 192) & ink
    if ndi.binary_opening(removable & strong_print, EIGHT).sum() > allowance:
        return mask
    # Preserve the antialiased print transition even where it arrives
    # slightly before the measured depth.
    retained_ink = (strong_print & (distance >= 2)) | gaps
    core = mask & (~removable | retained_ink)
    if ndi.label(core, EIGHT)[1] != 1:
        return mask
    return exterior_rim_only(mask, core, width)


def strip_sampled_ivory_rim(rgb, mask, width):
    """Find a warm perimeter band backed by a repeated transition into print."""
    if width < 7:
        return mask
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    chroma = high - low
    warm = (low >= 190) & (high >= 230) & (chroma <= 60)
    warm &= rgb[..., 0].astype(np.int16) - rgb[..., 2] >= 12
    if np.count_nonzero(warm & mask) < .02 * mask.sum():
        return mask
    depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    layers = np.ceil(depth).astype(np.intp)
    area = np.bincount(layers[mask], minlength=width + 1)
    ivory = np.bincount(layers[warm & mask], minlength=width + 1)
    coverage = ivory[:width + 1] / np.maximum(1, area[:width + 1])
    if not (coverage[2:width - 1] >= .70).any():
        return mask

    # The depth of the first substantial ink edge determines where the
    # band ends, even when the same ivory also appears inside the print.
    strong = mask & ((low < 176) | (chroma >= 65))
    ink = ndi.binary_fill_holes(ndi.binary_opening(strong, EIGHT, iterations=2), EIGHT)
    boundary = ink & ~ndi.binary_erosion(ink, EIGHT)
    hits = np.bincount(layers[boundary], minlength=width + 1)
    transition = np.convolve(hits[:width + 1], [1, 2, 1], mode='same')
    valid = np.flatnonzero((coverage[3:width - 3] >= .70) &
                           (coverage[4:width - 2] >= .70)) + 3
    if not valid.size:
        return mask
    # Choose the strongest transition just inside a pair of pale layers.
    depths = np.unique(np.clip(valid[:, None] + np.arange(2, 6), 7, width))
    end = depths[np.argmax(transition[depths])]
    if (hits[max(1, end - 2):end + 3].sum() < .32 * area[1]
            or hits[1:max(1, end - 5)].sum() > .12 * area[1]
            or coverage[end] > .78):
        return mask

    pale = (low >= 177) & (high >= 205) & (chroma <= 62)
    distance = ndi.distance_transform_edt(~ink)
    in_band = (depth <= end - 1) | ((depth <= end) & (distance <= 2))
    band = mask & pale & in_band & ~ink & ~strong
    rim = ndi.binary_propagation((layers == 1) & band, structure=EIGHT, mask=band)
    core = mask & ~rim
    if not rim.any():
        return mask
    labels, count = ndi.label(core, EIGHT)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        body = labels == (sizes[1:].argmax() + 1)
        flakes = core & ~body
        # The old cut line sometimes leaves gray fragments in the exterior
        # band. Keep substantial ink and anything still near the inner print.
        protected = (chroma >= 55) | (high < 100) | (depth > end - 2)
        uncertain = flakes & protected
        printed = ndi.binary_opening(uncertain & (depth > 2), EIGHT)
        close_to_print = uncertain & ndi.binary_dilation(body, EIGHT, iterations=2)
        if printed.any() or close_to_print.sum() > 6 or flakes.sum() > .025 * mask.sum():
            return mask
        core = body
    return exterior_rim_only(mask, core, width)


def strip_owner_rims(rgba, owners, width, paper_color=None, clean_join_residue=False,
                     detect_tinted=False, ivory_only=False):
    """Find existing die-cut material separately for each sticker."""
    replaced = []
    rim_pixels = np.zeros(owners.shape, dtype=bool)
    if width:
        boxes = ndi.find_objects(owners)
        under_white = {}
        for index, box in enumerate(boxes, 1):
            if box is None:
                continue
            local = owners[box]
            labels, _ = ndi.label(local == index, EIGHT)
            removed = 0
            baked_paper_pixels = 0
            join_residue_pixels = 0
            tinted_rim_pixels = 0
            off_white_rim_pixels = 0
            layered_rim_pixels = 0
            sampled_white_rim_pixels = 0
            sampled_ivory_rim_pixels = 0
            printed_keyline_rim_pixels = 0
            partial_pale_rim_pixels = 0
            neutral_paper_rim_pixels = 0
            uniform_alpha_rim_pixels = 0
            for component, region in enumerate(ndi.find_objects(labels), 1):
                original = labels[region] == component
                pixels = rgba[box][region]
                rgb = pixels[..., :3]
                core = original
                if not ivory_only:
                    sampled = strip_sampled_white_rim(rgb, original, width)
                    if sampled is not original:
                        rim = original & ~sampled
                        rim_pixels[box][region] |= rim
                        count = int(rim.sum())
                        sampled_white_rim_pixels += count
                        removed += count
                        continue
                    uniform = strip_uniform_alpha_rim(pixels, original, width) if detect_tinted else original
                    if detect_tinted and uniform is original:
                        firm = original & (pixels[..., 3] >= 128)
                        if 0 < np.count_nonzero(original & ~firm) <= .01 * original.sum():
                            measured = strip_uniform_alpha_rim(pixels, firm, width)
                            if measured is not firm:
                                uniform = exterior_rim_only(original, measured, width)
                    if uniform is not original:
                        rim = original & ~uniform
                        rim_pixels[box][region] |= rim
                        count = int(rim.sum())
                        uniform_alpha_rim_pixels += count
                        removed += count
                        continue
                    core = exterior_rim_only(original, strip_white_rim(rgb, original, width), width)
                    layered, cream = (strip_layered_rim(pixels, original, width)
                                      if detect_tinted else (original, False))
                    layered = exterior_rim_only(original, layered, width)
                    if detect_tinted and layered is original:
                        layered, cream = strip_layered_rim(pixels, original, width, warm_paper=True)
                        layered = exterior_rim_only(original, layered, width)
                    if detect_tinted and layered is original:
                        layered = strip_even_cream_rim(pixels, original, width)
                        layered = exterior_rim_only(original, layered, width)
                        cream = layered is not original
                    if layered is not original:
                        count = int((original & ~layered).sum())
                        if cream:
                            tinted_rim_pixels += count
                        else:
                            layered_rim_pixels += count
                        core = layered
                    elif detect_tinted:
                        extended = strip_white_rim_over_dark_keyline(rgb, original, width, core)
                        extended = exterior_rim_only(original, extended, width)
                        if extended is original:
                            extended = core
                        if extended is not core:
                            off_white_rim_pixels += int((core & ~extended).sum())
                            core = extended
                        tinted = strip_tinted_rim(pixels, original, width, core)
                        tinted = exterior_rim_only(original, tinted, width)
                        if tinted is original:
                            tinted = core
                        if tinted is not core:
                            extra = core & ~tinted
                            if core is original:
                                tinted_rim_pixels += int(extra.sum())
                                core = tinted
                            elif extra.any():
                                # Small transitions from the ink to a white rim
                                # can be cream-colored on an already cleaned sheet.
                                inside = ndi.binary_erosion(np.pad(core, 1), EIGHT)[1:-1, 1:-1]
                                if np.count_nonzero(extra & inside) >= .40 * extra.sum():
                                    under_white.setdefault(index, []).append((region, extra))
                    if core is not original and clean_join_residue:
                        trimmed = trim_joined_rim_residue(pixels, core, width)
                        join_residue_pixels += int((core & ~trimmed).sum())
                        core = trimmed
                    if core is original and paper_color is not None:
                        core = strip_baked_paper_rim(rgb, original, width, paper_color)
                        baked_paper_pixels += int((original & ~core).sum())
                if not (tinted_rim_pixels or layered_rim_pixels or off_white_rim_pixels or baked_paper_pixels):
                    ivory = strip_sampled_ivory_rim(rgb, original, width)
                    if ivory is not original and ivory.sum() < core.sum():
                        count = int((core & ~ivory).sum())
                        sampled_ivory_rim_pixels += count
                        tinted_rim_pixels += count
                        core = ivory
                keyline = strip_to_printed_keyline(rgb, original, width)
                if keyline is not original and keyline.sum() < core.sum():
                    count = int((core & ~keyline).sum())
                    printed_keyline_rim_pixels += count
                    core = keyline
                paper_core = strip_neutral_rim_from_tinted_paper(rgb, original, width)
                if paper_core is not original and paper_core.sum() < core.sum():
                    count = int((core & ~paper_core).sum())
                    neutral_paper_rim_pixels += count
                    core = paper_core
                if core is original:
                    partial = strip_partial_pale_rim(rgb, original, width)
                    partial_pale_rim_pixels += int((original & ~partial).sum())
                    core = partial
                rim = original & ~core
                rim_pixels[box][region] |= rim
                removed += int(rim.sum())
            if removed:
                replacement = {'source_label': index, 'removed_pixels': removed}
                if sampled_white_rim_pixels:
                    replacement['sampled_white_rim_pixels'] = sampled_white_rim_pixels
                if sampled_ivory_rim_pixels:
                    replacement['sampled_ivory_rim_pixels'] = sampled_ivory_rim_pixels
                if printed_keyline_rim_pixels:
                    replacement['printed_keyline_rim_pixels'] = printed_keyline_rim_pixels
                if partial_pale_rim_pixels:
                    replacement['partial_pale_rim_pixels'] = partial_pale_rim_pixels
                if neutral_paper_rim_pixels:
                    replacement['neutral_paper_rim_pixels'] = neutral_paper_rim_pixels
                if uniform_alpha_rim_pixels:
                    replacement['uniform_alpha_rim_pixels'] = uniform_alpha_rim_pixels
                if baked_paper_pixels:
                    replacement['baked_paper_pixels'] = baked_paper_pixels
                if join_residue_pixels:
                    replacement['join_residue_pixels'] = join_residue_pixels
                if tinted_rim_pixels:
                    replacement['tinted_rim_pixels'] = tinted_rim_pixels
                if off_white_rim_pixels:
                    replacement['off_white_rim_pixels'] = off_white_rim_pixels
                if layered_rim_pixels:
                    replacement['layered_rim_pixels'] = layered_rim_pixels
                replaced.append(replacement)
        # A warm line under an existing white rim can be intentional artwork.
        # A repeated second border across the sheet is stronger evidence.
        if len(under_white) >= max(1, (2 * len(boxes) + 4) // 5):
            for replacement in replaced:
                index = replacement['source_label']
                for region, extra in under_white.get(index, ()):
                    rim = rim_pixels[boxes[index - 1]][region]
                    count = int((extra & ~rim).sum())
                    if count:
                        rim |= extra
                        replacement['removed_pixels'] += count
                        replacement['tinted_rim_pixels'] = replacement.get('tinted_rim_pixels', 0) + count
    return rim_pixels, replaced


def trim_pale_projections(rgb, core, width, radius=8):
    """Trim narrow paper-colored tabs exposed after removing the old rim."""
    radius = min(radius, width)
    if radius < 5:
        return core
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    opened = ndi.binary_opening(np.pad(core, radius), x * x + y * y <= radius * radius)
    opened = opened[radius:-radius, radius:-radius]
    labels, _ = ndi.label(core & ~opened, EIGHT)
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    paper = (low >= 145) & (high >= 215) & (high - low <= 75)
    trimmed = core.copy()
    max_area = min(450, .003 * core.sum())
    for index, box in enumerate(ndi.find_objects(labels), 1):
        spur = labels[box] == index
        area = spur.sum()
        if 14 <= area <= max_area and paper[box][spur].all():
            trimmed[box] &= ~spur
    return trimmed if ndi.label(trimmed, EIGHT)[1] == 1 else core


def prepare_tiles(rgba, grid=None, anchors=None, max_trim=24):
    if anchors is None:
        core, details, mask = find_silhouettes(rgba, grid)
        owners, _ = ndi.label(core, EIGHT)
        if (details['background'] == 'solid' and details.get('separation_inferred_gap')
                and np.median(rgba[0, :, :3]) > 225):
            owners, restored = preserve_opaque_split_artwork(rgba[..., :3], mask, owners)
            if restored:
                details['recovered_foreground_pixels'] = restored
    else:
        mask, background = object_mask(rgba)
        supports = (artwork_seeds(rgba, mask, max(36, round(mask.size * .014)))
                    if background != 'pale_checkerboard' else ())
        owners, seam, distance = anchor_owners(mask, anchors, supports)
        details = {'background': background, 'sticker_count': len(anchors),
                   'segmentation': 'guided_sticker_centers', **separation_details(rgba, seam, distance)}
    if ((details['background'] in ('source_alpha', 'checkerboard_grid', 'pale_checkerboard') or anchors is not None)
            and not details.get('removed_baked_dark_gutters')):
        owners = attach_fragments(rgba, mask, owners, details['background'], guided=anchors is not None)
    if details['background'] != 'source_alpha':
        from border_polish import pale_edge_ridges

        ridges = pale_edge_ridges(rgba, labels=owners, margin=1,
                                 baked_matte=details['background'] == 'pale_checkerboard')
        owners[ridges] = 0
        if ridges.any():
            details['pale_edge_ridge_pixels_removed'] = int(ridges.sum())
    if anchors is not None:
        kind = details['background']
        near_white_solid = kind == 'solid' and np.median(rgba[0, :, :3]) > 225
        if kind in ('checkerboard', 'checkerboard_grid') or near_white_solid:
            fill_checker_gaps(rgba, owners)
            details['reconstructed_pale_contours'] = True
    if anchors is not None and details['background'] == 'source_alpha' and details['separation_pixels']:
        deleted = trim_dark_join(rgba, mask, owners)
        details['guided_trim_pixels'] = deleted
    paper_color = None
    if details['background'] == 'solid':
        rgb = rgba[..., :3]
        edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        matte = np.median(edge, axis=0)
        if matte[2] >= 210 and matte[0] - matte[2] >= 9:
            paper_color = matte
    clean_join_residue = (details['background'] == 'source_alpha' and
                          details['separation_pixels'] > 0)
    # The tint mask already excludes the neutral outer rim. A second color
    # strip here can mistake exposed cream paper for another cut band.
    ivory_only = details['background'] in ('pale_checkerboard', 'near_white_solid')
    rim_source = rgba if details['background'] == 'source_alpha' else np.where(owners[..., None] > 0, rgba, 0)
    rim_pixels, replaced = strip_owner_rims(rim_source, owners, max_trim, paper_color, clean_join_residue,
                                           detect_tinted=details['background'] == 'source_alpha',
                                           ivory_only=ivory_only)
    if max_trim and details.get('removed_baked_dark_gutters'):
        isolated = rgba.copy()
        isolated[(owners == 0) | rim_pixels] = 0
        rim_pixels |= white_fringe_mask(isolated)
    if replaced and details['background'] == 'source_alpha':
        stripped = rgba.copy()
        stripped[rim_pixels] = 0
        vicinity = ndi.binary_dilation(rim_pixels, EIGHT, iterations=min(3, max_trim))
        residue = stripped_rim_residue(stripped, vicinity) & (owners > 0)
        residue_by_owner = np.bincount(owners[residue])
        boxes = ndi.find_objects(owners)
        for rim in replaced:
            if any(rim.get(key) for key in ('sampled_white_rim_pixels', 'sampled_ivory_rim_pixels',
                                            'printed_keyline_rim_pixels', 'partial_pale_rim_pixels',
                                            'neutral_paper_rim_pixels', 'uniform_alpha_rim_pixels')):
                continue
            index = rim['source_label']
            box = boxes[index - 1]
            core = (owners[box] == index) & ~rim_pixels[box]
            tabs = core & ~trim_pale_projections(rgba[box][..., :3], core, max_trim)
            if index < len(residue_by_owner) and residue_by_owner[index] >= 60:
                tabs |= residue[box] & (owners[box] == index)
            if tabs.any():
                rim_pixels[box] |= tabs
                rim['removed_pixels'] += int(tabs.sum())
                rim['rim_fringe_pixels'] = int(tabs.sum())
    owners[rim_pixels] = 0
    if replaced:
        from border_polish import pale_edge_ridges

        eligible = [item['source_label'] for item in replaced if not item.get('uniform_alpha_rim_pixels')]
        exposed = np.where(np.isin(owners, eligible), owners, 0)
        tabs = pale_edge_ridges(rgba, labels=exposed, tabs_only=True)
        if tabs.any():
            counts = np.bincount(owners[tabs], minlength=owners.max() + 1)
            owners[tabs] = 0
            for item in replaced:
                count = int(counts[item['source_label']])
                if count:
                    item['removed_pixels'] += count
                    item['rim_fringe_pixels'] = item.get('rim_fringe_pixels', 0) + count
    details['replaced_white_borders'] = replaced
    if details['background'] == 'source_alpha':
        deep = ndi.binary_erosion(rgba[..., 3] >= 192, EIGHT, iterations=7)
        removed = deep & (owners == 0) & ~rim_pixels
        loss = int(removed.sum())
        details['source_deep_pixels_omitted'] = loss
        rgb = rgba[..., :3]
        pale = (rgb.min(axis=2) >= 191) & (np.ptp(rgb, axis=2) <= 64)
        details['source_deep_pale_pixels_omitted'] = int((removed & pale).sum())
    tiles, bridged, pixels = connected_tiles(owners)
    details['bridged_fragments'] = bridged
    details['bridge_pixels'] = pixels
    return owners > 0, details, tiles
