"""Segment closed colored sticker rims without OpenCV.

Uses NumPy/SciPy for chroma detection, connected components, and filling
closed contours. White sticker interiors remain protected by the filled rim.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def segment_colored_rims(image, gap=5, border=4):
    src = np.asarray(image.convert('RGBA')).copy()
    rgb = src[:, :, :3].astype(np.float32)
    hi = rgb.max(axis=2)
    lo = rgb.min(axis=2)
    saturation = np.divide(hi - lo, hi, out=np.zeros_like(hi), where=hi > 0) * 255
    seed = (saturation > 35) & (hi > 65) & (src[:, :, 3] > 64)
    labels, n = ndi.label(seed, structure=np.ones((3, 3), bool))
    slices = ndi.find_objects(labels)
    h, w = seed.shape
    candidates = []
    for i, sl in enumerate(slices, 1):
        if sl is None:
            continue
        sy, sx = sl
        bh, bw = sy.stop - sy.start, sx.stop - sx.start
        area = int(np.count_nonzero(labels[sl] == i))
        if area < max(2500, h * w // 1000) or bw < 90 or bh < 90:
            continue
        candidates.append((i, sl, area))
    if not 2 <= len(candidates) <= 32:
        raise ValueError(f'Colored-rim detection found {len(candidates)} likely stickers; refusing uncertain contours')
    masks = []
    requested_border = border
    border = min(border, 2)
    for i, sl, area in candidates:
        component = labels[sl] == i
        # Fill the enclosed ivory/white area without erasing it. Unlike OpenCV's
        # external contour, this requires a truly closed rim; fail if unclosed.
        fill = ndi.binary_fill_holes(component)
        if int(fill.sum()) < area * 1.5:
            raise ValueError('Chromatic component is not a closed enclosing ribbon')
        mask = np.zeros((h, w), bool)
        mask[sl] = fill
        mask = ndi.binary_dilation(mask, iterations=border, structure=np.ones((3, 3), bool))
        masks.append(mask)
    owner = np.zeros((h, w), np.uint8)
    for j, mask in enumerate(masks, 1):
        if np.any((owner != 0) & mask):
            raise ValueError('Detected sticker silhouettes overlap')
        owner[mask] = j
    for j, mask in enumerate(masks, 1):
        near = ndi.binary_dilation(mask, iterations=gap, structure=np.ones((3, 3), bool))
        if np.any(near & (owner != 0) & (owner != j)):
            raise ValueError('Colored ribbons are too close to guarantee a 5px gap without trimming')
    out = src.copy()
    out[owner == 0] = 0
    for mask in masks:
        core = ndi.binary_erosion(mask, iterations=border, structure=np.ones((3, 3), bool))
        ring = mask & ~core
        out[ring, :3] = 255
        out[ring, 3] = 255
    cc, nc = ndi.label(out[:, :, 3] > 128, np.ones((3, 3), bool))
    areas = np.bincount(cc.ravel())[1:]
    substantial = int(np.sum(areas > 2500))
    if substantial != len(masks):
        raise ValueError(f'Output has {substantial} major components for {len(masks)} detected ribbons')
    return Image.fromarray(out), {'sticker_count': len(masks), 'separated_components': substantial, 'interior_deleted_pixels': 0, 'segmentation': 'closed_chromatic_ribbon_contours', 'preferred_gap_px': gap, 'border_px': border, 'requested_border_px': requested_border, 'status': 'cleaned'}, owner > 0
