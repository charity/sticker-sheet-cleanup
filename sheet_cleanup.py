#!/usr/bin/env python3
"""Sticker Sheet Cleanup command-line utility."""
from __future__ import annotations
import argparse, base64, hashlib, io, json, math, os, shlex, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from PIL.PngImagePlugin import PngInfo
from scipy import ndimage as ndi
def refine_alpha(mask, source_alpha):
    """Repair small mask defects, then antialias the exterior boundary.

    Only a three-pixel boundary neighborhood may change; fully opaque pixels
    farther inside retain their alpha and all original RGB values are retained.
    The repair is applied to individual connected components so nearby stickers
    cannot become joined by smoothing. No global erosion or large closing.
    """
    mask = np.asarray(mask, dtype=bool)
    labels, count = ndi.label(mask)
    repaired = np.zeros_like(mask)
    for idx, slc in enumerate(ndi.find_objects(labels), start=1):
        if slc is None:
            continue
        component = labels[slc] == idx
        if component.sum() < 16:
            continue
        # Use a padded crop to avoid distortions at the component's bounding box.
        local = np.pad(component, 5, mode='constant')
        # Majority filtering removes 1-2 px teeth/notches while retaining the
        # main shape and intentional larger-scale corners and protrusions.
        majority = ndi.median_filter(local.astype(np.uint8), size=5) > 0
        # Only change alpha within 3 pixels of the original silhouette.
        near = ndi.binary_dilation(local, iterations=3) & ~ndi.binary_erosion(local, iterations=3)
        smooth = np.where(near, majority, local)
        # Avoid newly connecting separate stickers or erasing large components.
        y, x = slc
        repaired[y, x] |= smooth[5:-5, 5:-5]
    # Antialias the repaired boundary, keeping deep interiors exactly opaque.
    coverage = ndi.gaussian_filter(repaired.astype(np.float32), sigma=0.65)
    alpha = np.clip(np.rint(coverage * 255), 0, 255).astype(np.uint8)
    deep = ndi.binary_erosion(mask, iterations=3)
    alpha[deep] = 255
    vicinity = ndi.binary_dilation(mask, iterations=3)
    alpha[~vicinity] = 0
    return np.minimum(alpha, source_alpha)

def checkerboard_fallback_legacy(rgba):
    """Recover sticker silhouettes when a high-contrast gray checkerboard
    defeats the original confidence heuristic. Never treat checker squares as
    foreground. This is intentionally conservative and fails closed.
    """
    rgb = rgba[..., :3].astype(np.int16)
    gray = rgb.mean(axis=2)
    spread = np.ptp(rgb, axis=2)
    # Checkerboard cells are neutral mid/light grays; sticker art has strong
    # chroma and/or near-black ink. A small opening suppresses isolated cells.
    seed = ((spread > 19) | (gray < 105)) & (rgba[..., 3] > 0)
    seed = ndi.binary_opening(seed, iterations=2)
    labels, count = ndi.label(seed)
    sizes = np.bincount(labels.ravel())
    good = np.flatnonzero((sizes > max(2500, seed.size // 700)) & (np.arange(len(sizes)) > 0))
    if not 1 <= len(good) <= 24:
        raise ValueError('Checkerboard fallback could not identify sticker regions')
    # Extend each illustrated core through its existing white die-cut margin.
    # Separate components are expanded independently; touching is not allowed.
    cores = np.isin(labels, good)
    expanded = ndi.binary_dilation(cores, iterations=10)
    # Reject backgrounds where this fallback is not an appropriate model.
    if not .08 <= expanded.mean() <= .84:
        raise ValueError('Checkerboard fallback silhouette uncertain')
    # Ensure the expanded silhouettes remain individually separable.
    expanded_labels, n = ndi.label(expanded)
    if n != len(good):
        raise ValueError('Checkerboard fallback would join neighboring stickers')
    return expanded, len(good)

def checkerboard_fallback(rgba):
    """Identify substantial sticker interiors, then retain adjacent white borders.

    The previous fallback used a high-chroma threshold and could fragment one
    illustrated sticker into multiple pieces. This one uses a low chroma
    threshold plus dark ink, then fills enclosed interiors. Gray checkerboard
    squares are excluded when expanding to recover the white die-cut border.
    """
    rgb = rgba[..., :3].astype(np.int16)
    gray = rgb.mean(axis=2)
    spread = np.ptp(rgb, axis=2)
    seed = ((spread > 10) | (gray < 105)) & (rgba[..., 3] > 0)
    core = ndi.binary_fill_holes(ndi.binary_closing(seed, iterations=6))
    labels, _ = ndi.label(core)
    counts = np.bincount(labels.ravel())
    minimum = max(2500, core.size // 250)
    good = np.flatnonzero((counts > minimum) & (np.arange(len(counts)) > 0))
    if not 1 <= len(good) <= 24:
        raise ValueError('Checkerboard fallback could not identify sticker regions')
    cores = np.isin(labels, good)
    # Grow only seven pixels: this captures the existing white die-cut buffer,
    # without filling the background's large checkerboard squares.
    expanded = ndi.binary_dilation(cores, iterations=7)
    checker_gray = (spread < 5) & (gray > 105) & (gray < 222)
    expanded &= cores | ~checker_gray
    # Drop any tiny disconnected remnants; all retained pixels must connect to
    # one of the substantial sticker cores.
    regions, _ = ndi.label(expanded)
    selected = np.unique(regions[cores])
    selected = selected[selected > 0]
    mask = np.isin(regions, selected)
    # Reject joins between neighboring stickers, rather than silently damage
    # their boundaries. In that case the caller can request a manual mask.
    result_labels, n = ndi.label(mask)
    if n != len(good):
        raise ValueError('Checkerboard fallback would join neighboring stickers')
    if not .06 <= mask.mean() <= .86:
        raise ValueError('Checkerboard fallback silhouette uncertain')
    return mask, len(good)

def remove_checkerboard(im, refine_edges=True):
    rgba = np.array(im.convert('RGBA'))
    edge_alpha = np.concatenate([rgba[0,:,3],rgba[-1,:,3],rgba[:,0,3],rgba[:,-1,3]])
    if np.mean(edge_alpha < 10) > .9:
        return Image.fromarray(rgba), {'status': 'already_transparent', 'edge_refinement': 'not_needed'}
    rgb = rgba[..., :3].astype(np.float32)
    gray = rgb.mean(axis=2)
    spread = np.ptp(rgb, axis=2)
    mean = ndi.gaussian_filter(gray, 9)
    std = np.sqrt(np.maximum(0, ndi.gaussian_filter(gray * gray, 9) - mean * mean))
    foreground = (spread >= 6) | (gray < 224) | ((std < 2.7) & (gray > 224))
    foreground = ndi.binary_opening(foreground, iterations=2)
    foreground = ndi.binary_closing(foreground, structure=ndi.generate_binary_structure(2, 1), iterations=12)
    foreground = ndi.binary_fill_holes(foreground)
    labels, n = ndi.label(foreground)
    counts = np.bincount(labels.ravel())
    keep = np.zeros(len(counts), bool)
    keep[1:] = counts[1:] >= 1500
    mask = keep[labels]
    strong = ((spread >= 7) | (gray < 215)) & (rgba[..., 3] > 0)
    connected = ndi.binary_dilation(mask, iterations=5)
    for _ in range(3):
        mask |= strong & connected
        connected = ndi.binary_dilation(mask, iterations=5)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    retained = int(mask.sum())
    if retained < mask.size * .06 or retained > mask.size * .85:
        try:
            mask, fallback_components = checkerboard_fallback_legacy(rgba)
        except ValueError:
            mask, fallback_components = checkerboard_fallback(rgba)
        keep = np.ones(fallback_components + 1, dtype=bool)
        used_fallback = True
    if refine_edges and not locals().get('used_fallback', False):
        rgba[..., 3] = refine_alpha(mask, rgba[..., 3])
    else:
        rgba[..., 3] = np.where(mask, rgba[..., 3], 0).astype(np.uint8)
    return Image.fromarray(rgba), {
        'status': 'processed',
        'segmentation': 'checkerboard_fallback' if locals().get('used_fallback', False) else 'original',
        'edge_refinement': 'enabled' if refine_edges and not locals().get('used_fallback', False) else 'disabled',
        'retained_fraction': round(float(mask.mean()), 4),
        'components': int(np.sum(keep[1:])),
    }

def strip_exterior_lines(image, max_width=5):
    """Preserve white border and all pixels behind it; remove qualifying exterior neutral fringe.

    Only removes pixels in a narrow perimeter band when an intact white barrier
    separates them from the interior. Does not smooth or replace the die-cut.
    """
    if max_width < 1 or max_width > 32:
        raise ValueError('max_width must be 1..32')
    arr = np.array(image.convert('RGBA'))
    rgb = arr[..., :3].astype(np.int16)
    alpha = arr[..., 3]
    if np.count_nonzero(alpha == 0) < alpha.size * .01:
        raise ValueError('Requires a genuinely transparent PNG; remove background first')
    occupied = alpha >= 16
    # A white/near-white barrier can be warm white, but not medium gray.
    white = occupied & (rgb.min(axis=2) >= 222) & (np.ptp(rgb, axis=2) <= 29)
    if not np.any(white):
        raise ValueError('No white die-cut boundary detected')
    # Exterior reachable without crossing the white barrier.
    passable = ~white
    seeds = np.zeros(occupied.shape, bool)
    seeds[0, :] = passable[0, :]
    seeds[-1, :] = passable[-1, :]
    seeds[:, 0] = passable[:, 0]
    seeds[:, -1] = passable[:, -1]
    exterior = ndi.binary_propagation(seeds, mask=passable, structure=np.ones((3,3), bool))
    # The fringe must be near both the exterior transparency and the white ring.
    dist_to_empty = ndi.distance_transform_edt(occupied)
    dist_to_white = ndi.distance_transform_edt(~white)
    neutral = np.ptp(rgb, axis=2) <= 24
    dark = rgb.max(axis=2) <= 205
    candidate = occupied & exterior & neutral & dark & (dist_to_empty <= max_width + 0.5) & (dist_to_white <= max_width + 1.5)
    # Do not erase a substantial contiguous dark region (could be a sticker itself).
    labels, count = ndi.label(candidate, np.ones((3,3), bool))
    if count:
        sizes = np.bincount(labels.ravel())
        # Per connected fringe, require thinness and adjacent white barrier.
        for i in range(1, count+1):
            region = labels == i
            if sizes[i] > max(1200, occupied.size * .002) or not np.any(ndi.binary_dilation(region, iterations=2) & white):
                candidate[region] = False
    out = arr.copy()
    out[candidate, 3] = 0
    out[candidate, :3] = 0
    return Image.fromarray(out), {'removed_pixels': int(candidate.sum()), 'white_pixels_preserved': int(white.sum())}

def process_exterior(path, output_dir=None, max_width=5, preview=False):
    path = Path(path)
    with Image.open(path) as im:
        output, stats = strip_exterior_lines(im, max_width=max_width)
    destination = (Path(output_dir) if output_dir else path.parent) / (path.stem + '-clean.png')
    if not preview:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve() == path.resolve():
            raise ValueError('Refusing to overwrite original')
        output.save(destination)
    return destination, stats

class ReviewRequired(ValueError):
    """The image cannot be processed confidently with the selected settings."""

STRUCTURE = np.ones((3, 3), bool)

DEFAULT_LOGO_B64 = 'iVBORw0KGgoAAAANSUhEUgAAANgAAADMCAYAAAARZ21gAAAACXBIWXMAABYlAAAWJQFJUiTwAAANyklEQVR4nO2dP3LbSBaHweGWUlmlA0iTKLV4AtqBYnlP4JlApWzJOYE5J1gyZCkY8QRrxgpWOAHtlMlIB2DJCldVKm6BfJJFEkAD6H+v+/2+Kke2SRDkw+v+uvu91nK5TACoS3u8eJckyV2SJPuB37zO8+XhN1sv/outFwbRM4gguDKGNl8cGQzUpj1eHCdJ8ndEd+6fz5eHX228MDIYaMJ1ZHfNWhZDgIFatMeLD0mSdCO7a0ft8WJg44URYKAuVucsHumTuDEKAgxUpj1e/JYkyftI79i+jYcHJAeoRERaXsWvz5eHd6ZeDBkMVKUvILgS0wIHGQwoiVDLq/j4fHl4a+KFkMFAFWIVG0UYy2IIMFAKaflzYXcp0/Z9Ey+EAAMqrKwPBcDAhLZHgIFCSMvHtqhclX0TDxdIDpALPb2zXeZHwu+QlrZHBgNF9BFcK7QEDzIY2IG0/Dch615VaKztkcFAHrGc9TJF4yyGAAMbtMeL0yRJPuOubPCehE9tEGBgG2mLylUZNtH2CDDwSnu8+CRYy6vYJ/FTCwQYeAuyVzl9EkCVQYCBFXSiF1q+nNqLz9D0QNJZL1NU1vbIYCChoSGCqzqVsxgymHAEnvUyxe/Pl4fKYy3IYCC2EmyuqLTbHgEmmEhLsLniqIq2R4DJBtlLD2WpNwSYUOjELrS8HspSb5AcAoGWN05hhxZkMJlIKcHmisIshgwmDGh5a+R2aEEGkwf2G9oh974iwAQhtASbK3JLvSHAZIHsZZedxWcEmBAi74zChZ3d9pAcAoCWd85rqTdkMBlAy7vldYcMMljkoASbN1ZnxpDB4gcl2PywymLIYBFDWv6/0u+DR35HBosbIy14QGMGCLC4wbqXX64xRIyc9nhxi0OVXrh/vjw8RgaLn0Yln4E2q+E5AixyaMFzJP0+OCZ92VmPAJNBpuofpd8Eh7xul0KACeD58vAHhIczJm+LkkJyCKI9XtyhDodVslHC6duWs8hgssC6mF2G2/2cEWCCoIl3Kv0+WOI+bxiOAJMHspgdBjTX3QABJgwqLzaRfh8M872oTj0CTCbQ9mYpHBUgwARCE3FoezNMy3qFIcDkMqSJOdCjdE6LABMKTchrtUMFO4y2tfw2CDDB0MQc2r4Zj1UeUAgwgCzWjFwtvw22SlXk4qaVjbWVHQ0dc3d1ttTu8dUeL76i4m8tVme9qvwHBFgFLm5anGtb/Hp1tiydB6hAQ4jafCwzh2/BELEanJW2dgajifqfZi4netKqwZUgwNRc3LS4l5zuUobVZYjF50rU2mqGACvh4qb1LpAFWRNZ7Af2KSqZFHWyLAIBVk4oJaePSMJoQdoei8/5PDZ5ACHACri4aWUT/y8sLy6fAWVcXVAkJ59hFS2/DQKsmND26u20zmkCTeCx+LxJpuUb3VsEWA4kDUJcF+pR5tUFWWyTxg8uBFg+Ie80N6XtUeptTVp01qsKCLAtAtDyKkxpe5wZW6M17EaAvSEgLa/ClLaXfmZsUmdROQ8E2CaxdII0pe0HgrV9pd3yKhBgRIBaXoUpbS918XmnBFsTEGA/iW04ZErbSyz19mjq94AAC1vLqzCl7aVlsX6TReU8EGBrYp7MmxAekkq9FZZga4L4AItAy6uAtq+H0WwtOsAi0vIqTC0+x36vSkuwNUF6BotFy6swou0FlHozPtcUWzKAJv+Sjslnw7vjq7Ol1uS9PV5kQ+q/zF0WG7ISbMYDTHIGk7ZLwZS2j7HUm5FF5TxEBljEWl6FKW0fW6m3SiXYmiA1g0neY2dCeGQiYGrmcryTnfWy9nsQF2ACtLwKU9o+lsVnq2ffREkO0vJ3QsxhGfdXZ0vtoWJ7vDhlWIy1Fqa1/DbSAmwQ2YZeHf64OltKP45iHTEBJlDLqzCi7UE5kuZgaHKwiRFtD8oRkcGY15b3jXZte1CMlAyGJ3UxxnaOg12iDzDS8l0Gl8IVU9oe5BB1gJGWR/ZSgyxmCQlDxKDXaUDYRB1gpKDRMUQN7pElpFjEb8K3R5WRXp0tMQezhBSLiCd0Mbg3FhERYFdny5h2f5tkcnW2rNVQDtRD0k4OPKk3adRQDtRDTIDRbgU0+v7JEPsQ7SPtPBgafa/JjqtgfdABogIM2v4V3ANHiKwqJVzbQ8s7RGpNDslPcGQvh4gMMMHaHlreMf/Qebun3sEnj0/E4d7o4avG/+8LK91mVcufdLp50uRuPktFbyRuPAd76h1km2izp+GR8auqRlbC+XRv9NBYNV/ctDKr2HN83b7406Y5POl0835I6XyWip7v6QwR+x6DK6H31n0iS+kYAi3viUYB9tQ7OGYyWe5TJm0EaXsJPzyIDU80zWADJrUF93Wr9FLpspg7hmRaXmeuCjSoHWBPvYOs2ORnRjf9M12TDlaru3oG2csjTTIYx2KVulnsNtJG39DynqkVYKTlORaQ6T71DnRtVWxZDLvlGVA3g3Eutay13kK77UfmLsc72C3PgMoB9tQ78K3lVRzRNeoQi7aHlmdCpQAjFR7CFzaAtl+BoSETqmYwLlpexb7ujysCbQ8tzwhlgNGickjbib7QNesQsvBA9mJElQwWYg8pqdoeWp4ZpQFG6jvEHefnArU9tDxDVBks5A6IWrIiQG0PLc+QwgB76h2E3iy8S59Bh1C0PbQ8U3IPXAak5VVk2v5r0zNjWUagvs7/dnrV9QluaHjS6WYi6piaczTdS/qDziQm81lqtZl5U4pONHNfVK7Ky5mxxg+LTNtf3LQ4349gtDwFVXYvP5m+nyed1Q6+77Sj53o+S1kMl3eGiIzOeplC68wYwVl4sP+uTjrdDyed7i01oe9ZfFi9p9HGQ1bC4KTT9d66aqdkwFPv4JrZcRQTTPZGD1pBcnHTuqYhDSduucy9ikoG0BDO1zpqtmHg03yWelu62AgwOlc183UxlunsjR6wRmSJggDjQCapPvgKsu0hYshaXkXMnw0Uk22fuz3pdHUP5TbiNYPRWa//RP5FfdwbPbC0TaHTMINlQ7hM0HytawEpYE5pflzljGKWyY5dy4+3FlHCE57jPEoiq10nOjUTaciX/bnOJAr9fsvWbfcpmJ2WkVsNEQM462UKE2fGgB4pZRJjBUmz7DefpacV2lN1TzrdTy6/v9b//vUuU5l3gRxHMcFqqKBTsBTsUnGIOJnPUqtLHiedbvb6f5X8k/v5LHU2ivmFhkxSgiuhz4phontS28GVrLNZlhn/KPknRy6Fxy+krmOsqFTEFLreOY8uF+vns3So+E07u5YXTR9zXcBtMAdzz3A+S+8cv2vZb9qZ6FgF2N7oIbaKSkWM6LMCdzzOZ6nz3SYU0JOCv3Z2SuTtQnPsjRAehdSh54bP9kWFm6Bd7VN8DTCyajGvhQ1gDr3gbaf/fJaWvbcT0bFxXGVv9DCgQ4qxrYnd740e9B4e09YpnV3ixF1yvmQ95GVwTiv1WY067zzYQLGOECJ6YmPaygLrluFyxj2WHHizcx5sb/RwHZm2TzVbzSaM60IeJdMW5pWMKarJEdOXppu9uNeF7FOGBQzJDTDacV6kOENiYmBRmXsTb+0mhMAeZWXbQs9i+lp+2vrAtF3TNp9JwgBmFAYYLciqdidzZmhgUZl79noLshhDqhQeDXHx+VH7BzdlXUkqj24ybTk9igHUlAYYLcyGuHevr7WovJYGIQ6RkcWYoWz+QNo+pHY+3+madQilXdM20PbMqNofLKTd9rFreRXQ9oyoFGCk7UNYfE4NFLUJfZgFbc+IOk3QQ8hiete41vIhtmvaBtqeCZUDjJQ358VnE2e9YnryI4sxoE4GS2h+w1Hbm1hUDr1d0zbQ9gyoFWCMz4wNDWj5GJ/4yGKeqZvBEvrSOGn77KyXrpruR1pZC9reM7UDjDIFpy/NhJb/Yuxq+AFt75EmGYzTmTETZ71iH0ZB23ukUYARHLKYid3yMWh5FdD2nmgcYLSgO/V47RMsKtcCWcwDRT2aq/Kbq+o8OegdpIxPy6tYa/vzMPo5x4JWgJHwCK/fVrxaXsXQZxk1iejMwUImVi2vAtreMfICLH4trwLa3iESM5j0yT60vUNkBZgcLa8C2t4R0jIYntw/wb1wgJwAk6flVXQpowOLyAgwuVpeRUhl6YJESgaTquVVHFF5OmCJ+AMMWl7FANreHrpbpUIAQ8Ny9mnTtG4m+2j7Qpswn6Ve55mt5XLp8/3tss5ef8f7AQ1yvmxF81kYEfcQcd390eeO/1CQ0ADfCxIkBybx5aA5vEXiD7B1Fgu5S4xtBsn5Es3hLRH3HOyFtSW7g6rf4T45X6LHs0VkrIOtn9AYKu4SUs+BIJGRwV6Ytr5hu9QraXK+xFYpy0jb7Iss9hNkLwfICrDzpe9CPVwYkfwBlpF44FJ6FoOWd4i8AIO2h5Z3iCzJ8YJcbQ8t7xiZVaXkanuIDcfIzGAvyNL20PIekFoX8QVJWQzZywOyA0yOtoeW94T0DJYIyGLQ8h5BgMWv7aHlPSJbcrwQr7aHlvcMMlgStbaH2PAMMthb4tL20PIMQAbbJKYsJn3PJQsQYG+JR9tPkvOlXgdQYAQE2C6hP/kfkb34gADbJnxtP4SW5wMkRx7hantoeWYgg+URrrbH0JAZyGBlhKXtoeUZggxWTkgZAdmLIQiwMsLR9tDyTEGAqeGeGaDlGYMAU8Ff20PLMwaSowp8tT20PGeSJPk/F2uWiKdRHNgAAAAASUVORK5CYII='

def default_logo():
    with Image.open(io.BytesIO(base64.b64decode(DEFAULT_LOGO_B64))) as image:
        return image.convert('RGBA')

def edge_pixels(array):
    return np.concatenate((array[0], array[-1], array[1:-1, 0], array[1:-1, -1]))

def connected_to_edge(mask):
    seeds = np.zeros_like(mask)
    seeds[0] = mask[0]
    seeds[-1] = mask[-1]
    seeds[:, 0] = mask[:, 0]
    seeds[:, -1] = mask[:, -1]
    return ndi.binary_propagation(seeds, structure=STRUCTURE, mask=mask)

def checker_evidence(rgb):
    """Look for repeated alternating neutral runs, rather than assuming gray is a grid."""
    h, w = rgb.shape[:2]
    votes = []
    levels = []
    for line in (rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]):
        neutral = np.ptp(line.astype(np.int16), axis=1) <= 10
        gray = line.mean(axis=1)
        valid = neutral & (gray >= 155)
        if valid.mean() < .85:
            continue
        low, high = np.percentile(gray[valid], [15, 85])
        if not 10 <= high - low <= 100:
            continue
        binary = gray > (low + high) / 2
        changes = np.flatnonzero(binary[1:] != binary[:-1]) + 1
        runs = np.diff(changes)
        if len(runs) < 5:
            continue
        median = np.median(runs)
        regular = np.mean(np.abs(runs - median) <= max(2, median * .25))
        if regular >= .7 and 2 <= median <= min(h, w) / 3:
            votes.append(regular)
            levels.extend([low, high])
    return len(votes) >= 2, levels

def classify_background(rgba):
    alpha_edge = edge_pixels(rgba[..., 3])
    if np.mean(alpha_edge <= 8) >= .90:
        return 'transparent', []
    rgb = rgba[..., :3]
    edge = edge_pixels(rgb).astype(np.int16)
    neutral = np.ptp(edge, axis=1) <= 10
    white = neutral & (edge.min(axis=1) >= 240)
    if white.mean() >= .90:
        return 'white', []
    checker, levels = checker_evidence(rgb)
    if checker:
        return 'checkerboard', levels
    return 'preserve', []

def label_components(mask):
    labels, count = ndi.label(mask, STRUCTURE)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    return labels, areas

def extract_core(rgba, mode, levels=(), min_area=32, max_trim=24):
    """Remove exterior neutral bands and detached, thin enclosing cut-line rings.

    Never synthesize artwork colors. Enclosed white lettering/ivory interiors are
    recovered by filling holes in each retained artwork component.
    """
    rgb = rgba[..., :3].astype(np.int16)
    alpha = rgba[..., 3]
    spread = np.ptp(rgb, axis=2)
    bright_neutral = (spread <= 10) & (rgb.min(axis=2) >= 235)
    if mode == 'transparent':
        initial = alpha >= 128
    else:
        threshold = max(145, min(levels) - 18) if levels else 235
        possible_bg = (spread <= 12) & (rgb.min(axis=2) >= threshold)
        initial = ~connected_to_edge(possible_bg | (alpha == 0))
        initial &= alpha > 0
    if not initial.any():
        raise ReviewRequired('No foreground found; image may be blank.')
    # Remove only neutral white pixels; colored/ivory pixels remain exact.
    candidate = initial & ~bright_neutral
    labels, areas = label_components(candidate)
    # Scale the speck threshold to the sheet while retaining small test images.
    component_floor = max(min_area, int(areas[1:].max(initial=0) * .001))
    core = np.zeros_like(candidate)
    removed_rings = 0
    removed_fragments = 0
    colorful_area = np.count_nonzero(initial & (spread > 12))
    if colorful_area < max(16, initial.sum() * .002):
        raise ReviewRequired('Nearly monochrome sheet: white artwork and white border are ambiguous. Supply --mask.')
    for i, slices in enumerate(ndi.find_objects(labels), start=1):
        if slices is None or areas[i] < component_floor:
            continue
        local = labels[slices] == i
        filled = ndi.binary_fill_holes(local)
        density = local.sum() / filled.sum()
        thickness = ndi.distance_transform_edt(np.pad(local, 1)).max()
        if thickness <= 2 and areas[i] < areas[1:].max() * .01:
            removed_fragments += 1
            continue
        # A detached black/gray cut line encloses a large empty interior.
        # Colorful ribbon outlines are artwork, regardless of their thickness.
        has_color = np.any((spread[slices] > 12) & local)
        if not has_color and np.min(rgb[slices][local]) >= 80:
            removed_fragments += 1
            continue
        if not has_color and density < .25 and thickness <= max_trim:
            removed_rings += 1
            continue
        core[slices] |= filled
    if not core.any():
        raise ReviewRequired('No substantial artwork components found; supply --mask.')
    # Do not fill original alpha holes or invent pixels outside the original silhouette.
    core &= initial
    if core[0].any() or core[-1].any() or core[:, 0].any() or core[:, -1].any():
        raise ReviewRequired('Substantial foreground reaches the canvas edge; add padding or supply --mask.')
    before_labels, before_areas = label_components(initial)
    removed = initial & ~core
    trim_depth = float(ndi.distance_transform_edt(~core)[removed].max()) if removed.any() else 0
    # Isolated tiny noise is allowed; deep removal within a substantial source
    # component means that the border/artwork inference is unreliable.
    substantial = before_areas[before_labels] >= component_floor
    deep = removed & substantial & (ndi.distance_transform_edt(~core) > max_trim)
    if deep.any():
        raise ReviewRequired(f'Removal extends more than {max_trim}px from artwork; supply --mask or increase --max-trim after review.')
    return core, {'removed_cutline_rings': removed_rings,
                  'removed_thin_fragments': removed_fragments,
                  'removed_pixels': int(removed.sum()), 'maximum_trim_distance': round(trim_depth, 2)}

def valid_spacing(owners, gap=5):
    """Different subject pixels need at least gap empty pixels along both axes."""
    maximum = ndi.maximum_filter(owners, size=2 * gap + 1, mode='constant', cval=0)
    occupied = owners > 0
    minimum = ndi.minimum_filter(np.where(occupied, owners, np.iinfo(np.int32).max),
                                 size=2 * gap + 1, mode='constant',
                                 cval=np.iinfo(np.int32).max)
    return not np.any(occupied & ((minimum != owners) | (maximum != owners)))

def nudge_touching_sticker(items, positions, width, height, gap, limit):
    """Resolve a small conflict by shifting a single sticker."""
    masks = [item['tile'][..., 3] > 0 for item in items]
    halos = [ndi.binary_dilation(np.pad(mask, gap), STRUCTURE, iterations=gap) for mask in masks]

    def touches(index, x, y, neighbor):
        mask = masks[index]
        nx, ny = positions[neighbor]
        nx, ny = nx - gap, ny - gap
        halo = halos[neighbor]
        left, right = max(x, nx), min(x + mask.shape[1], nx + halo.shape[1])
        top, bottom = max(y, ny), min(y + mask.shape[0], ny + halo.shape[0])
        if left >= right or top >= bottom:
            return False
        return bool(np.any(mask[top - y:bottom - y, left - x:right - x] &
                           halo[top - ny:bottom - ny, left - nx:right - nx]))

    conflicts = [{i, j} for i, (x, y) in enumerate(positions)
                 for j in range(i + 1, len(positions)) if touches(i, x, y, j)]
    if not conflicts:
        return None
    candidates = sorted(set.intersection(*conflicts))
    for step in range(1, limit + 1):
        for index in candidates:
            old_x, old_y = positions[index]
            h, w = masks[index].shape
            for dx, dy in ((-step, 0), (step, 0), (0, -step), (0, step)):
                x, y = old_x + dx, old_y + dy
                if x < gap or y < gap or x + w > width - gap or y + h > height - gap:
                    continue
                if not any(touches(index, x, y, j) for j in range(len(items)) if j != index):
                    adjusted = positions.copy()
                    adjusted[index] = x, y
                    return adjusted
    return None


def arrange(rgba, core, border=4, gap=5, logo=None, logo_size=None,
            logo_inches=.5, logo_corner='bottom-left', pieces=None, reuse_borders=False,
            redraw_source_contours=False, replace_tinted_rims=(), source_rim_reasons=None,
            contour_scale=1.6, nudge_rim_joins=False):
    """Move whole sticker tiles without resampling; enlarge to exact integer 7:4."""
    from border_polish import (finish_straight_keylines, has_finished_rim, inspect_border, new_rim_pinholes,
                              redraw_existing_contour, smooth_edge)

    source_rim_reasons = source_rim_reasons or {}
    if gap < 3:
        raise ValueError('gap must be at least 3 pixels')
    if logo_size is not None and logo_size < 8:
        raise ValueError('logo_size must be positive')
    if not 0 < logo_inches <= 2:
        raise ValueError('logo_inches must be between 0 and 2')
    if logo_corner not in ('top-left', 'top-right', 'bottom-left', 'bottom-right'):
        raise ValueError('Invalid logo corner')
    if pieces is None:
        labels, _ = label_components(core)
        pieces = [(box, labels[box] == index, None)
                  for index, box in enumerate(ndi.find_objects(labels), 1)]
    if reuse_borders:
        source_alpha = np.pad(rgba[..., 3], border + 2)
        source_components = []
        # Test low-opacity joins first. With a complete set of rims and no
        # artwork cut, the foreground threshold can also recover contours
        # separated by segmentation but connected by translucent residue.
        opacities = (1, 8, 16, 96) if redraw_source_contours else (1, 8)
        for opacity in opacities:
            source_labels, _ = ndi.label(rgba[..., 3] >= opacity, STRUCTURE)
            source_components.append((source_labels, ndi.find_objects(source_labels),
                                      np.bincount(source_labels[core])))
    items = []
    for i, (slices, local, bridge) in enumerate(pieces, 1):
        yy, xx = slices
        footprint = local if bridge is None else local | bridge
        # Extra room for the antialiased edge outside the nominal dilation.
        padding = border + 2
        padded = np.pad(footprint, padding)
        envelope = ndi.binary_fill_holes(padded)
        ring = (ndi.binary_dilation(envelope, STRUCTURE, iterations=border) & ~envelope
                if border else np.zeros_like(padded))
        tile = np.zeros((*padded.shape, 4), np.uint8)
        tile[ring] = 255
        interior = tile[padding:padding + local.shape[0], padding:padding + local.shape[1]]
        interior[local] = rgba[slices][local]
        if bridge is not None:
            interior[bridge] = 255
        action, reason = 'redraw', 'sticker requires a new border'
        polished = 0
        offset_x = offset_y = padding
        source_contour_used = False
        reason = source_rim_reasons.get(i, reason)
        if (reuse_borders and border and i not in replace_tinted_rims
                and i not in source_rim_reasons):
            for source_labels, source_boxes, retained_by_component in source_components:
                ids = np.unique(source_labels[slices][local])
                if len(ids) != 1 or not ids[0] or retained_by_component[ids[0]] != local.sum():
                    continue
                source_box = source_boxes[ids[0] - 1]
                old_tile = np.pad(rgba[source_box], ((2, 2), (2, 2), (0, 0)))
                member = np.pad(source_labels[source_box] == ids[0], 2)
                old_tile[~member] = 0
                dy = yy.start - source_box[0].start + 2
                dx = xx.start - source_box[1].start + 2
                old_artwork = np.zeros(member.shape, dtype=bool)
                old_artwork[dy:dy + local.shape[0], dx:dx + local.shape[1]] = local
                action, reason = inspect_border(old_tile, old_artwork, border)
                finished = action == 'redraw' and has_finished_rim(old_tile, border)
                redrawn = None
                if redraw_source_contours and action == 'redraw' and not finished:
                    redrawn = redraw_existing_contour(old_tile, old_artwork, border)
                if finished:
                    action, reason = 'keep', 'verified smooth white exterior'
                if action == 'keep':
                    tile, polished = (old_tile, 0) if finished else smooth_edge(old_tile, old_artwork, width=border)
                    if polished:
                        action, reason = 'polish', 'small irregularities in the outer white edge'
                elif redrawn is not None:
                    tile, polished = redrawn
                    reason = 'redrawn on existing thin die-cut contour'
                if action == 'keep' or action == 'polish' or redrawn is not None:
                    source_contour_used = True
                    ring = (tile[..., 3] > 0) & ~ndi.binary_fill_holes(old_artwork, STRUCTURE)
                    if finished:
                        ring &= np.all(tile[..., :3] == 255, axis=2)
                    offset_x, offset_y = dx, dy
                break
        if border and not source_contour_used:
            scale = max(contour_scale, 2.5) if i in replace_tinted_rims else contour_scale
            minimum_width = border - 1 if scale >= 3 else 0
            tile, polished = smooth_edge(tile, padded, force=True, scale=scale,
                                         minimum_width=minimum_width)
            ring = (tile[..., 3] > 0) & ~envelope
        if reuse_borders and border and action == 'redraw':
            if source_contour_used:
                old_alpha, protected = old_tile[..., 3], old_artwork
            else:
                old_alpha = source_alpha[yy.start:yy.stop + 2 * padding,
                                         xx.start:xx.stop + 2 * padding]
                protected = padded
            pinholes = new_rim_pinholes(tile, old_alpha, protected, border)
            tile[pinholes] = 255
            polished += int(pinholes.sum())
            ring |= pinholes
        if border:
            trim, fill = finish_straight_keylines(tile, border)
            fill &= ring | (tile[..., 3] == 0)
            if trim.any():
                # Leave a continuous white margin even where the inferred
                # line is slightly inside the retained artwork.
                near_artwork = ndi.binary_dilation((tile[..., 3] > 0) & ~ring, STRUCTURE,
                                                   iterations=max(1, border - 1))
                trim &= ring & ~near_artwork
            tile[trim] = 0
            tile[fill] = 255
            ring = (ring & ~trim) | fill
            polished += int((trim | fill).sum())
        visible_y, visible_x = np.nonzero(tile[..., 3])
        y0, y1 = visible_y.min(), visible_y.max() + 1
        x0, x1 = visible_x.min(), visible_x.max() + 1
        # Keep the artwork rectangle available for exact pixel verification.
        y0, y1 = min(y0, offset_y), max(y1, offset_y + local.shape[0])
        x0, x1 = min(x0, offset_x), max(x1, offset_x + local.shape[1])
        tile, ring = tile[y0:y1, x0:x1], ring[y0:y1, x0:x1]
        offset_x, offset_y = offset_x - x0, offset_y - y0
        items.append({'tile': tile, 'source_label': i,
                      'source_box': [xx.start, yy.start, xx.stop, yy.stop],
                      'source_mask': local, 'ring_mask': ring, 'ring_count': int(ring.sum()),
                      'artwork_offset': (offset_x, offset_y),
                      'border_action': action if border else 'none', 'border_reason': reason,
                      'polished_pixels': polished})
    if not items:
        raise ReviewRequired('Mask is empty.')
    # Preserve reading order despite slightly different tops of neighboring shapes.
    row_tolerance = max(5, np.median([it['tile'].shape[0] for it in items]) * .25)
    ordered_rows = []
    for item in sorted(items, key=lambda it: it['source_box'][1]):
        if not ordered_rows or item['source_box'][1] - ordered_rows[-1][0]['source_box'][1] > row_tolerance:
            ordered_rows.append([])
        ordered_rows[-1].append(item)
    items = [it for row in ordered_rows for it in sorted(row, key=lambda it: it['source_box'][0])]
    logo_source = None
    if logo is not None:
        logo = logo.convert('RGBA')
        bounds = logo.getchannel('A').getbbox()
        if bounds is None:
            raise ValueError('Logo is fully transparent.')
        logo_source = logo.crop(bounds)

    def logo_side(k):
        return logo_size if logo_size is not None else max(8, round(k * logo_inches))

    def logo_tile_for(k):
        if logo_source is None:
            return None
        side = logo_side(k)
        tile = Image.new('RGBA', (side, side), 'white')
        padding = max(2, round(side * .12))
        mark = ImageOps.contain(logo_source, (max(1, side - 2 * padding),) * 2, Image.Resampling.LANCZOS)
        tile.alpha_composite(mark, ((side - mark.width) // 2, (side - mark.height) // 2))
        ImageDraw.Draw(tile).rectangle((0, 0, side - 1, side - 1), outline='black', width=max(1, round(k / 150)))
        return np.array(tile)

    def reserved(k):
        return logo_side(k) + gap if logo_source is not None else 0
    h, w = core.shape
    margin = gap
    k = max(math.ceil(w / 7), math.ceil(h / 4), 1)

    def render(k, positions):
        width, height = 7 * k, 4 * k
        logo_tile = logo_tile_for(k)
        top_reserved = reserved(k) if logo_corner.startswith('top') else 0
        bottom_reserved = reserved(k) if logo_corner.startswith('bottom') else 0
        if width * height > 80_000_000:
            raise ReviewRequired('Layout would exceed 80 million pixels; use smaller inputs.')
        result = np.zeros((height, width, 4), np.uint8)
        owners = np.zeros((height, width), np.int32)
        placements = []
        for i, (item, (x, y)) in enumerate(zip(items, positions), 1):
            tile = item['tile']
            th, tw = tile.shape[:2]
            if x < margin or y < margin + top_reserved or x + tw > width - margin or y + th > height - margin - bottom_reserved:
                return None
            mask = tile[..., 3] > 0
            target = result[y:y + th, x:x + tw]
            owner = owners[y:y + th, x:x + tw]
            if np.any(owner[mask]):
                return None
            target[mask] = tile[mask]
            owner[mask] = i
            ax, ay = item['artwork_offset']
            placements.append({'source_box': item['source_box'], 'source_label': item['source_label'],
                               'artwork_origin': [x + ax, y + ay]})
        logo_box = None
        if logo_tile is not None:
            lh, lw = logo_tile.shape[:2]
            x = margin if logo_corner.endswith('left') else width - margin - lw
            y = margin if logo_corner.startswith('top') else height - margin - lh
            mask = logo_tile[..., 3] > 0
            result[y:y + lh, x:x + lw][mask] = logo_tile[mask]
            owners[y:y + lh, x:x + lw][mask] = len(items) + 1
            logo_box = [x, y, x + lw, y + lh]
        if not valid_spacing(owners, gap):
            return None
        return result, placements, logo_box

    offset_x, offset_y = (7 * k - w) // 2, (4 * k - h) // 2
    positions = [(it['source_box'][0] - it['artwork_offset'][0] + offset_x,
                  it['source_box'][1] - it['artwork_offset'][1] + offset_y) for it in items]
    rendered = render(k, positions)
    if rendered is None and nudge_rim_joins and logo is None:
        adjusted = nudge_touching_sticker(items, positions, 7 * k, 4 * k, gap, 2 * border + gap)
        if adjusted is not None:
            rendered = render(k, adjusted)
            if rendered is not None:
                positions = adjusted
    repacked = rendered is None
    if repacked:
        original_scale = k
        for spread in (1.025, 1.05, 1.10, 1.20, 1.35):
            k = math.ceil(original_scale * spread) + math.ceil((border + gap) / 2)
            positions = [
                (round(((x0 + x1) * spread - (x1 - x0)) / 2) + (7 * k - round(w * spread)) // 2 - ax,
                 round(((y0 + y1) * spread - (y1 - y0)) / 2) + (4 * k - round(h * spread)) // 2 - ay)
                for item in items for x0, y0, x1, y1 in (item['source_box'],)
                for ax, ay in (item['artwork_offset'],)
            ]
            rendered = render(k, positions)
            if rendered is not None:
                break
        if rendered is None:
            k = original_scale
    if rendered is None:
        k = max(k, math.ceil((max(it['tile'].shape[1] for it in items) + 2 * margin) / 7),
                math.ceil((max(it['tile'].shape[0] for it in items) + 2 * margin + reserved(k)) / 4))
        for _ in range(200):
            width, height = 7 * k, 4 * k
            top_reserved = reserved(k) if logo_corner.startswith('top') else 0
            bottom_reserved = reserved(k) if logo_corner.startswith('bottom') else 0
            boxes, positions = [], []
            fits = True
            for it in items:
                th, tw = it['tile'].shape[:2]
                xs = sorted({margin, *(box[2] + gap for box in boxes)})
                ys = sorted({margin + top_reserved, *(box[3] + gap for box in boxes)})
                chosen = None
                for y in ys:
                    for x in xs:
                        if x + tw > width - margin or y + th > height - margin - bottom_reserved:
                            continue
                        if all(x + tw + gap <= bx0 or bx1 + gap <= x or
                               y + th + gap <= by0 or by1 + gap <= y
                               for bx0, by0, bx1, by1 in boxes):
                            chosen = (x, y)
                            break
                    if chosen is not None:
                        break
                if chosen is None:
                    fits = False
                    break
                x, y = chosen
                positions.append(chosen)
                boxes.append((x, y, x + tw, y + th))
            if fits:
                dx = (width - margin - max(b[2] for b in boxes)) // 2
                dy = (height - margin - bottom_reserved - max(b[3] for b in boxes)) // 2
                positions = [(x + dx, y + dy) for x, y in positions]
                rendered = render(k, positions)
                if rendered is not None:
                    break
            k = max(k + 1, math.ceil(k * 1.04))
        if rendered is None:
            raise ReviewRequired('Could not create a separated 7:4 layout.')
    result, placements, logo_box = rendered
    artwork_preserved, border_white = True, True
    for item, (x, y) in zip(items, positions):
        th, tw = item['tile'].shape[:2]
        target = result[y:y + th, x:x + tw]
        x0, y0, x1, y1 = item['source_box']
        mask = item['source_mask']
        ax, ay = item['artwork_offset']
        artwork_preserved &= bool(np.array_equal(target[ay:ay+y1-y0, ax:ax+x1-x0][mask],
                                                  rgba[y0:y1, x0:x1][mask]))
        rim_colors = target[item['ring_mask'], :3]
        pure_white = bool(np.all(rim_colors == 255))
        border_white &= pure_white
        acceptable_white = ((rim_colors.min(axis=1) >= 240).all() and
                            (np.ptp(rim_colors, axis=1) <= 9).all())
        if not acceptable_white or (item['border_action'] == 'redraw' and not pure_white):
            raise RuntimeError('Final layout failed border color validation.')
    if not artwork_preserved:
        raise RuntimeError('Final layout failed artwork/border validation.')
    return result, {'layout_repacked': repacked, 'placements': placements,
                    'size': [7 * k, 4 * k], 'canvas_ratio': '7:4',
                    'minimum_transparent_gap_px': gap, 'spacing_verified': True,
                    'logo_box': logo_box,
                    'dpi': k, 'print_size_inches': [7, 4],
                    'logo_corner': logo_corner if logo_box else None,
                    'logo_square_inches': logo_side(k) / k if logo_box else None,
                    'artwork_rgb_preserved': artwork_preserved,
                    'retained_artwork_rgba_preserved': artwork_preserved, 'border_pure_white': border_white,
                    'white_border_pixels': sum(it['ring_count'] for it in items),
                    'border_actions': [{'source_label': it['source_label'], 'action': it['border_action'],
                                        'reason': it['border_reason'], 'polished_pixels': it['polished_pixels']}
                                       for it in items]}

def parse_measure(value, total, default=None):
    if value is None:
        return default
    v = str(value).strip().lower()
    if v.endswith('%'):
        return round(float(v[:-1]) * total / 100)
    if v.endswith('px'):
        v = v[:-2]
    return round(float(v))

def overlay_logo(image, logo, x='0px', y='0px', width=None, height=None,
                 anchor='top-left', opacity=100):
    if not 0 <= opacity <= 100:
        raise ValueError('Logo opacity must be 0..100')
    canvas = image.convert('RGBA')
    logo = logo.convert('RGBA')
    bbox = logo.getchannel('A').getbbox()
    if bbox is None:
        raise ValueError('Logo is fully transparent')
    logo = logo.crop(bbox)
    w = parse_measure(width, canvas.width)
    h = parse_measure(height, canvas.height)
    if w is None and h is None:
        w = max(1, round(canvas.width * .1))
    if w is None:
        w = round(h * logo.width / logo.height)
    if h is None:
        h = round(w * logo.height / logo.width)
    if min(w, h) < 1:
        raise ValueError('Logo dimensions must be positive')
    logo = logo.resize((w, h), Image.Resampling.LANCZOS)
    if opacity != 100:
        logo.putalpha(logo.getchannel('A').point(lambda a: round(a * opacity / 100)))
    px = parse_measure(x, canvas.width, 0)
    py = parse_measure(y, canvas.height, 0)
    ax = {'left': 0, 'center': .5, 'right': 1}[anchor.split('-')[-1] if '-' in anchor else 'center']
    ay = {'top': 0, 'center': .5, 'bottom': 1}[anchor.split('-')[0] if '-' in anchor else 'center']
    px -= round(w * ax)
    py -= round(h * ay)
    if px < 0 or py < 0 or px + w > canvas.width or py + h > canvas.height:
        raise ValueError('Logo would extend outside canvas')
    canvas.alpha_composite(logo, (px, py))
    return canvas, [px, py, px+w, py+h]

def strip_exterior_bands(rgba, core, max_strip=16):
    """Discard neutral white/gray/black exterior bands before making a fresh border.

    Scan inward from each component boundary, stopping at the first substantial
    colorful artwork edge. A uniformly neutral artwork cannot be distinguished
    safely from a neutral cut line, so it is left for manual masking.
    """
    if max_strip <= 0:
        return core, {'exterior_strip_px': []}
    rgb = rgba[..., :3].astype(np.int16)
    chroma = np.ptp(rgb, axis=2)
    labels, areas = label_components(core)
    output = np.zeros_like(core)
    depths = []
    for i, slices in enumerate(ndi.find_objects(labels), 1):
        if slices is None:
            continue
        local = labels[slices] == i
        if local.sum() < 40:
            output[slices] |= local
            continue
        distance = ndi.distance_transform_edt(local)
        local_chroma = chroma[slices]
        trim = 0
        for depth in range(1, max_strip + 1):
            shell = local & (distance >= depth) & (distance < depth + 1)
            if shell.sum() < 12:
                break
            colorful = (local_chroma[shell] >= 20).mean()
            if colorful >= .27:
                break
            trim = depth
        if trim:
            # Do not remove an entire thin component or reduce it to scraps.
            retained = local & (distance > trim)
            if retained.sum() < local.sum() * .55:
                trim = 0
                retained = local
            output[slices] |= retained
        else:
            output[slices] |= local
        depths.append(trim)
    if not output.any():
        raise ReviewRequired('Stripping removed all foreground; use --strip 0 or --mask.')
    return output, {'exterior_strip_px': depths}

def _low_cost_seam(cost, center, half_width):
    """Dynamic-programming seam, with at most one pixel lateral movement per step."""
    length, breadth = cost.shape
    lo = max(1, int(center - half_width))
    hi = min(breadth - 1, int(center + half_width) + 1)
    if hi - lo < 4:
        raise ReviewRequired('Insufficient space to search for a separator')
    local = cost[:, lo:hi].astype(np.float32).copy()
    x = np.arange(lo, hi)
    local += (np.abs(x - center) / max(half_width, 1)) ** 2 * 3
    dp = local[0].copy()
    parent = np.zeros((length, hi-lo), np.int8)
    for y in range(1, length):
        prev = np.stack((np.r_[np.inf, dp[:-1]], dp,
                         np.r_[dp[1:], np.inf]), axis=0)
        choice = np.argmin(prev, axis=0)
        parent[y] = choice.astype(np.int8) - 1
        dp = local[y] + np.min(prev, axis=0)
    route = np.zeros(length, np.int32)
    route[-1] = np.argmin(dp)
    for y in range(length - 1, 0, -1):
        route[y-1] = route[y] + parent[y, route[y]]
    return route + lo

def split_touching_grid(rgba, core, columns, rows, separation=2):
    """Find low-cost curved gutter paths, without dividing colored artwork.

    Unlike Voronoi partitioning, seams seek transparent or neutral border
    pixels, and may bend to follow irregular die-cut edges. Any seam through
    substantial colored artwork is rejected rather than damaging the image.
    """
    if columns < 1 or rows < 1 or columns * rows > 64:
        raise ValueError('Grid must contain between 1 and 64 cells')
    h, w = core.shape
    ys, xs = np.nonzero(core)
    if len(xs) < columns * rows * 100:
        raise ReviewRequired('Not enough foreground for grid segmentation')
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    rgb = rgba[..., :3].astype(np.int16)
    chroma = np.ptp(rgb, axis=2)
    # Transparent pixels are preferred; neutral exterior bands are permitted;
    # colored artwork is prohibitively expensive.
    neutral = chroma < 34
    cost = np.where(~core, .05, np.where(neutral, 4., 1000.)).astype(np.float32)
    cut = np.zeros_like(core)
    seam_details = []
    for col in range(1, columns):
        center = left + (right-left) * col / columns
        route = _low_cost_seam(cost, center, max(12, (right-left) / columns * .32))
        yy = np.arange(h)
        bad = core[yy, route] & ~neutral[yy, route]
        if bad.sum() > max(2, h * .003):
            raise ReviewRequired('Vertical gutter crosses colored artwork; no output written')
        cut[yy, route] = True
        seam_details.append({'direction':'vertical', 'colored_pixels':int(bad.sum())})
    for row in range(1, rows):
        center = top + (bottom-top) * row / rows
        route = _low_cost_seam(cost.T, center, max(12, (bottom-top) / rows * .32))
        xx = np.arange(w)
        bad = core[route, xx] & ~neutral[route, xx]
        if bad.sum() > max(2, w * .003):
            raise ReviewRequired('Horizontal gutter crosses colored artwork; no output written')
        cut[route, xx] = True
        seam_details.append({'direction':'horizontal', 'colored_pixels':int(bad.sum())})
    cut = ndi.binary_dilation(cut, iterations=max(1, separation)) & core & neutral
    out = core & ~cut
    labels, areas = label_components(out)
    substantial = [i for i in range(1, len(areas)) if areas[i] >= max(100, out.sum()*.01)]
    if len(substantial) != columns*rows:
        raise ReviewRequired(f'Gutter search found {len(substantial)} substantial stickers, expected {columns*rows}; no output written')
    result = np.isin(labels, substantial)
    removed_colored = cut & (chroma >= 34)
    if removed_colored.any():
        raise RuntimeError('Seam removal touched colored pixels')
    return result, {'grid':[columns,rows], 'grid_seam':'minimum-cost-curved-gutters',
                    'grid_removed_pixels':int(cut.sum()), 'seams':seam_details}

def selective_edge_cleanup(rgba, core, mode, max_strip=16, allow_split=False):
    """Recover the INNER edge of a light die-cut band, per sticker.

    Rather than eroding the silhouette by a fixed distance, identify exterior-
    connected light pixels and the dark printed boundary immediately inside.
    Fill interior holes so ivory artwork and lettering are never treated as
    exterior border. Refuse ambiguous stickers instead of making ragged cuts.
    """
    if mode == 'add' or max_strip == 0:
        return core, {'inner_boundary_recovery': 'disabled', 'selective_removed_pixels': 0}
    rgb = rgba[..., :3].astype(np.int16)
    spread = np.ptp(rgb, axis=2)
    bright = np.min(rgb, axis=2) >= 177
    light_neutral = bright & (spread <= 48)
    labels, areas = label_components(core)
    result = np.zeros_like(core)
    info = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        local = labels[sl] == i
        if local.sum() < 100:
            result[sl] |= local
            continue
        # Only light pixels connected to the EXTERIOR are eligible for removal.
        # Interior cream lettering and artwork are protected by the dark contour.
        dist = ndi.distance_transform_edt(local)
        light = local & light_neutral[sl] & (dist <= max_strip)
        # Small neutral gray antialiasing pixels belong to the border as well.
        light |= local & (np.ptp(rgb[sl], axis=2) < 28) & (rgb[sl].mean(axis=2) > 145) & (dist <= max_strip)
        seeds = light & (dist <= 1.5)
        exterior_white = ndi.binary_propagation(seeds, mask=light, structure=STRUCTURE)
        # Smooth the inner boundary of the removed white rim to avoid tabs.
        body = local & ~exterior_white
        body = ndi.binary_fill_holes(body) & local
        if mode in ('both', 'replace'):
            # Only remove the first dark pixel at the newly exposed edge.
            dark_edge = body & ~ndi.binary_erosion(body)
            dark = (rgb[sl].max(axis=2) < 105) & (np.ptp(rgb[sl], axis=2) < 32)
            body &= ~(dark_edge & dark)
        # Remove narrow rectangular remnants left by broken border bands.
        # A small disk opening rounds only protrusions narrower than 6px.
        yy, xx = np.ogrid[-3:4, -3:4]
        disk = (xx*xx + yy*yy) <= 9
        # Round small exterior spurs; validate that the sticker body remains connected.
        body = ndi.binary_opening(body, structure=disk)
        if mode == 'cutline':
            # Keep the original white die-cut; a dark outline under it cannot
            # safely be removed without reconstructing that border.
            raise ReviewRequired('cutline-only mode needs a separate cutline mask; refusing destructive inference')
        removed = local & ~body
        # White rim should be largely light, and stay within max_strip of exterior.
        dist = ndi.distance_transform_edt(local)
        rim = removed & (dist <= max_strip + 2)
        if removed.sum() < local.sum()*.002 or removed.sum() > local.sum()*.20:
            raise ReviewRequired(f'Border width for sticker {i} is ambiguous; original unchanged')
        if (removed & (dist > max_strip + 2)).sum() > max(50, removed.sum()*.025):
            raise ReviewRequired(f'Border for sticker {i} exceeds --strip; original unchanged')
        if light_neutral[sl][rim].mean() < .52:
            raise ReviewRequired(f'Exterior pixels of sticker {i} are not a consistent white band')
        body_labels, body_areas = label_components(body)
        substantial = [j for j in range(1,len(body_areas)) if body_areas[j] > body.sum()*.02]
        if len(substantial) != 1 and not allow_split:
            raise ReviewRequired(f'Border removal would split sticker {i}; original unchanged')
        if len(substantial) != 1 and allow_split:
            info.append({'component': i, 'forced_split': True, 'parts': len(substantial)})
        result[sl] |= body
        info.append({'component': i, 'removed_pixels': int(removed.sum()),
                     'light_rim_fraction': round(float(light_neutral[sl][rim].mean()), 3)})
    if not result.any():
        raise ReviewRequired('No artwork after border removal')
    return result, {'inner_boundary_recovery': 'printed-body-contour',
                    'edge_bands': info, 'selective_removed_pixels': int((core & ~result).sum())}

def assert_border_clearance(core, border, gap=5):
    """Reject a sheet if new borders would overlap or leave under 5px gap.

    This tool does not move stickers. The sheet assembler handles reflow.
    Only substantial alpha components count as stickers; tiny fragments still
    remain a review concern and are not silently discarded.
    """
    labels, areas = label_components(core)
    if len(areas) <= 2:
        return
    radius = 2 * border + gap
    if radius == 0:
        return
    slices = ndi.find_objects(labels)
    for i, sl in enumerate(slices, 1):
        if sl is None or areas[i] < 100:
            continue
        y, x = sl
        pad = radius + 1
        y0, y1 = max(0, y.start-pad), min(core.shape[0], y.stop+pad)
        x0, x1 = max(0, x.start-pad), min(core.shape[1], x.stop+pad)
        neighborhood = labels[y0:y1, x0:x1]
        other = (neighborhood != 0) & (neighborhood != i) & (areas[neighborhood] >= 100)
        if not other.any():
            continue
        mine = neighborhood == i
        distances = ndi.distance_transform_edt(~mine)
        if np.any(other & (distances < radius)):
            raise ReviewRequired(
                f'Stickers {i} and neighboring artwork are too close for '
                f'{border}px borders plus {gap}px transparent clearance; '
                'run Sheet Assembler to space them apart first. '
                'No output written.')

def carve_clearance(result, core, border, gap=5):
    """Cut a transparent seam where independently inferred stickers would collide.

    Voronoi ownership is derived from the *artwork cores*, not the white ring.
    A 3-pixel exclusion on each side of the ownership boundary leaves at least
    five completely transparent pixels, even when this sacrifices artwork.
    """
    labels, areas = label_components(core)
    substantial = np.flatnonzero(areas >= 100)
    substantial = substantial[substantial != 0]
    if len(substantial) < 2:
        return result, {'clearance_cut_pixels': 0, 'clearance_gap_px': gap}
    # Small flecks do not establish separate sticker ownership.
    owners = np.where(np.isin(labels, substantial), labels, 0).astype(np.int32)
    distance, indices = ndi.distance_transform_edt(owners == 0, return_indices=True)
    nearest = owners[tuple(indices)]
    # A Voronoi boundary only matters where sticker footprints are close enough
    # to collide after the die-cut border is drawn.
    radius = (gap + 1) // 2
    footprint = result[..., 3] > 0
    # Determine whether a competing owner is within radius in either axis.
    # Use max/min filtering on nearest-owner labels; label numbers are arbitrary,
    # but min != max iff the neighborhood contains more than one owner.
    lo = ndi.minimum_filter(nearest, size=2 * radius + 1, mode='nearest')
    hi = ndi.maximum_filter(nearest, size=2 * radius + 1, mode='nearest')
    seam = footprint & (lo != hi)
    # Never carve distant artwork just because a Voronoi boundary crosses it.
    seam &= distance <= border + radius + 1
    result = result.copy()
    result[seam] = (0, 0, 0, 0)
    return result, {'clearance_cut_pixels': int(seam.sum()), 'clearance_gap_px': gap,
                    'clearance_may_trim_artwork': bool(np.any(seam & core))}

def _grid_owners(rgba, mask, columns, rows):
    """Find curved, low-ink-cost boundaries; never require pre-separated components."""
    h,w=mask.shape
    ys,xs=np.nonzero(mask)
    if not len(xs):
        raise ValueError('No opaque sticker pixels detected after background removal')
    l,r,t,b=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    rgb=rgba[...,:3].astype(np.int16)
    chroma=np.ptp(rgb,axis=2)
    white=(rgb.min(axis=2)>210)&(chroma<22)
    # Allow cuts through artwork as a last resort; favor transparent gutters and white margins.
    cost=np.where(~mask,0.01,np.where(white,1.0,np.where(chroma<30,9.,45.))).astype(np.float32)
    owner=np.zeros((h,w),np.int16)
    colid=np.zeros((h,w),np.int16)
    rowid=np.zeros((h,w),np.int16)
    for c in range(1,columns):
        center=l+(r-l)*c/columns
        route=_low_cost_seam(cost,center,max(15,(r-l)/columns*.36))
        colid+=(np.arange(w)[None,:]>route[:,None]).astype(np.int16)
    for rr in range(1,rows):
        center=t+(b-t)*rr/rows
        route=_low_cost_seam(cost.T,center,max(15,(b-t)/rows*.36))
        rowid+=(np.arange(h)[:,None]>route[None,:]).astype(np.int16)
    owner=np.where(mask,1+rowid*columns+colid,0)
    return owner

def _normalize_component(mask, rgb, max_trim=24, smoothing=2):
    """Remove exterior-connected light rim up to max_trim; sacrifice minor artwork at edges."""
    if mask.sum()<100:
        return np.zeros_like(mask)
    # Work only in the bounding region, with enough space to compute the edge.
    boundary=mask & ~ndi.binary_erosion(mask)
    dist=ndi.distance_transform_edt(mask)
    spread=np.ptp(rgb.astype(np.int16),axis=2)
    white=(rgb.min(axis=2)>=215)&(spread<=28)
    # Estimate the continuous exterior white band by radial depth histogram.
    # Uniform erosion avoids drilling holes through white clouds/lettering.
    fractions=[]
    for depth in range(1,max_trim+1):
        shell=mask & (dist>=depth) & (dist<depth+1)
        fractions.append(float(white[shell].mean()) if shell.any() else 0.)
    if not fractions or fractions[0]<.25:
        trim=1
    else:
        transition=next((j+1 for j in range(2,len(fractions))
                         if fractions[j]<.34 and fractions[j-1]<.62),None)
        trim=min(max_trim,transition if transition is not None else min(max_trim,10))
    body=ndi.binary_erosion(mask,iterations=max(1,trim))
    if smoothing:
        yy,xx=np.ogrid[-smoothing:smoothing+1,-smoothing:smoothing+1]
        disk=(xx*xx+yy*yy)<=smoothing*smoothing
        body=ndi.binary_opening(body,structure=disk)
        body=ndi.binary_closing(body,structure=disk)
    # Never grow outside source artwork during smoothing.
    return body & mask

def _normalize(rgba, border=5, gap=5, max_trim=24, grid=None, smooth=2):
    source=rgba[...,3]>=96
    if not source.any():
        raise ValueError('No opaque foreground pixels after transparency preprocessing')
    labels,areas=label_components(source)
    substantial=[i for i in range(1,len(areas)) if areas[i]>=max(120,source.sum()*.006)]
    if grid is None:
        if len(substantial) in (6,7) and rgba.shape[1]/rgba.shape[0]>1.45:
            grid=(4,2) # Joined-border fallback for common eight-sticker sheets
        else:
            owners=np.where(np.isin(labels,substantial),labels,0).astype(np.int16)
    if grid is not None:
        owners=_grid_owners(rgba,source,*grid)
    identities=[i for i in np.unique(owners) if i!=0 and np.sum(owners==i)>100]
    if not identities:
        raise ValueError('No substantial sticker regions found; check input background')
    if len(identities) == 1 and grid is None and rgba.shape[1] / rgba.shape[0] > 1.3:
        raise ValueError('Only one connected sticker region detected on a wide sheet. Multiple stickers may be joined by their borders; supply --grid CxR (for example --grid 3x1). No output written.')
    h,w=source.shape
    art=np.zeros_like(rgba)
    core_labels=np.zeros((h,w),np.int16)
    records=[]
    for idx,i in enumerate(identities,1):
        yy,xx=np.where(owners==i)
        y0,y1=max(0,int(yy.min())-max_trim-8),min(h,int(yy.max())+max_trim+9)
        x0,x1=max(0,int(xx.min())-max_trim-8),min(w,int(xx.max())+max_trim+9)
        sl=np.s_[y0:y1,x0:x1]
        local=(owners[sl]==i)
        body=_normalize_component(local,rgba[sl][...,:3],max_trim,smooth)
        if body.sum()<max(40,local.sum()*.08):
            # Rather than aborting over uncertain artwork, retain a small inward trim.
            body=ndi.binary_erosion(local,iterations=2)
        region=art[sl]
        region[body]=rgba[sl][body]
        region[body,3]=255
        core_labels[sl][body]=idx
        records.append({'sticker':idx,'source_pixels':int(local.sum()),'artwork_pixels':int(body.sum())})
    if not (core_labels>0).any():
        raise ValueError('All sticker artwork disappeared after trimming; original preserved')
    # Border from each artwork region, never from preexisting ragged white silhouette.
    result=np.zeros_like(rgba)
    for idx in range(1,len(records)+1):
        yy,xx=np.where(core_labels==idx)
        if not len(xx):continue
        pad=border+2
        y0,y1=max(0,yy.min()-pad),min(h,yy.max()+pad+1)
        x0,x1=max(0,xx.min()-pad),min(w,xx.max()+pad+1)
        sl=np.s_[y0:y1,x0:x1]
        local=core_labels[sl]==idx
        ring=(~local)&(ndi.distance_transform_edt(~local)<=border)
        # Competing stickers' artwork will be restored after the ring pass.
        target=result[sl]
        target[ring]=(255,255,255,255)
    body=core_labels>0
    result[body]=art[body]
    # Establish a Voronoi ownership boundary from the individual artwork masks.
    _,indices=ndi.distance_transform_edt(~body,return_indices=True)
    nearest=core_labels[tuple(indices)]
    radius=(gap+1)//2
    lo=ndi.minimum_filter(nearest,size=2*radius+1,mode='nearest')
    hi=ndi.maximum_filter(nearest,size=2*radius+1,mode='nearest')
    seam=(lo!=hi)&(result[...,3]>0)
    result[seam]=0
    # Verify final components and 3px minimum gap using a dilation test.
    finalmask=result[...,3]>0
    lab,area=label_components(finalmask)
    large=[j for j in range(1,len(area)) if area[j]>max(80,finalmask.sum()*.005)]
    if len(large)<len(identities):
        raise ValueError(f'Clearance failure: {len(identities)} stickers identified but only {len(large)} separate output regions; original preserved. Try --grid CxR.')
    return Image.fromarray(result),{'sticker_count':len(identities),'separated_components':len(large),'border_px':border,'preferred_gap_px':gap,'minimum_gap_px':3,'max_trim_px':max_trim,'smoothing_px':smooth,'sticker_details':records,'clearance_cut_pixels':int(seam.sum()),'status':'cleaned'},body

def clean_image(image, border=5, background='auto', mask=None, min_area=32,
                max_trim=24, force=False, strip=24, edge_mode='replace', grid=None):
    rgba=np.array(image.convert('RGBA'))
    if mask is not None:
        rgba[...,3]=np.asarray(mask.convert('L'))
    if edge_mode not in ('replace','add','both','white','cutline'):
        raise ValueError(f'Unsupported edge mode: {edge_mode}')
    if border<0:raise ValueError('--border must be a nonnegative integer')
    if max_trim<0 or max_trim>256:raise ValueError('--max-trim must be between 0 and 256')
    if edge_mode in ('both','white','cutline'):
        border=0
    result,report,core=_normalize(rgba,border=border,gap=5,max_trim=max_trim,grid=grid,smooth=2)
    report['background']='transparent'
    report['edge_mode']=edge_mode
    report['size']=list(image.size)
    return result,report,core

def composite(image, color):
    background = Image.new('RGBA', image.size, color)
    return Image.alpha_composite(background, image.convert('RGBA')).convert('RGB')

def make_preview(original, cleaned, core, title=''):
    w, h = original.size
    scale = min(1, 700 / w, 450 / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    canvas = Image.new('RGB', (size[0] * 2, (size[1] + 30) * 2 + 30), '#dddddd')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill='black')
    overlay = original.convert('RGBA').copy()
    if core is not None:
        tint = np.zeros((h, w, 4), dtype=np.uint8)
        tint[core] = (0, 255, 100, 110)
        overlay = Image.alpha_composite(overlay, Image.fromarray(tint))
    panels = [('original', composite(original, '#999999')),
              ('result on dark gray', composite(cleaned, '#303030')),
              ('inferred artwork mask (green)', composite(overlay, '#999999')),
              ('result on magenta', composite(cleaned, '#ce59ad'))]
    for i, (label, panel) in enumerate(panels):
        x, y = (i % 2) * size[0], 30 + (i // 2) * (size[1] + 30)
        draw.text((x + 8, y + 7), label, fill='black')
        fitted = ImageOps.contain(panel, size, Image.Resampling.LANCZOS)
        canvas.paste(fitted, (x + (size[0] - fitted.width) // 2, y + 27 + (size[1] - fitted.height) // 2))
    return canvas

def atomic_png(image, destination, overwrite=False, dpi=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.stickers-', suffix='.png', dir=destination.parent)
    os.close(fd)
    try:
        image.save(temporary, format='PNG', **({'dpi': (dpi, dpi)} if dpi else {}))
        with Image.open(temporary) as check:
            check.load()
            if check.size != image.size or not np.array_equal(np.array(check), np.array(image)):
                raise RuntimeError('Saved PNG did not round-trip exactly.')
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomic, exclusive publication; source and destination share a filesystem.
            os.link(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)

def remove_solid_background(image, tolerance=22):
    """Remove only edge-connected pixels matching a nearly uniform canvas color.

    Never remove dark pixels inside a sticker: their enclosing white border
    prevents the edge-connected flood from entering the sticker.
    """
    arr = np.array(image.convert('RGBA'))
    rgb = arr[..., :3].astype(np.int16)
    edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    reference = np.median(edge, axis=0)
    edge_dist = np.max(np.abs(edge-reference), axis=1)
    if np.mean(edge_dist <= tolerance) < .94:
        raise ValueError('Canvas edge is not a sufficiently uniform solid color; cannot safely identify solid background')
    match = np.max(np.abs(rgb-reference), axis=2) <= tolerance
    exterior = connected_to_edge(match)
    # Allow small compression/noise at the outside edge, but never cross a
    # contrasting sticker border to enter the interior.
    alpha = arr[..., 3]
    alpha[exterior] = 0
    arr[..., 3] = alpha
    if exterior.mean() < .01:
        raise ValueError('Solid-color flood removed less than 1% of canvas; no exterior background identified')
    return Image.fromarray(arr), {'status':'processed', 'segmentation':'solid_edge_flood',
        'estimated_background_rgb':[int(round(x)) for x in reference],
        'removed_fraction':round(float(exterior.mean()),4)}

def remove_embedded_checker_remnants(image):
    """Remove opaque checkerboard wedges left in otherwise transparent PNGs.

    Preserve sticker interiors by recovering substantial dark/chromatic cores,
    filling their enclosed areas, and retaining only a narrow exterior margin.
    """
    rgba = np.array(image.convert('RGBA'))
    alpha = rgba[..., 3] > 0
    rgb = rgba[..., :3].astype(np.int16)
    spread = np.ptp(rgb, axis=2)
    gray = rgb.mean(axis=2)
    neutral_gray = alpha & (spread < 9) & (gray >= 140) & (gray <= 246)
    if neutral_gray.sum() < 500:
        return image.convert('RGBA'), {'removed_checker_pixels': 0}
    # Only invoke this recovery if neutral checker-like pixels touch the
    # transparent exterior; ordinary gray artwork must remain intact.
    near_exterior = ndi.binary_dilation(~alpha, iterations=2)
    if (neutral_gray & near_exterior).sum() < 100:
        return image.convert('RGBA'), {'removed_checker_pixels': 0}
    # Neutral checkerboard and old white cut lines can form broad opaque wedges.
    # Flood through neutral light pixels from the exterior; sticker interiors
    # remain protected by their colored/dark outlines.
    neutral = alpha & (spread < 13) & (gray > 132)
    exterior_seed = neutral & ndi.binary_dilation(~alpha, iterations=2)
    exposed = ndi.binary_propagation(exterior_seed, mask=neutral, structure=STRUCTURE)
    alpha = alpha & ~exposed
    seeds = alpha & ((spread > 20) | (gray < 115))
    seeds = ndi.binary_fill_holes(ndi.binary_closing(seeds, iterations=5))
    labels, count = ndi.label(seeds, STRUCTURE)
    sizes = np.bincount(labels.ravel())
    keep_ids = np.flatnonzero((sizes > max(3000, alpha.size // 500)) & (np.arange(len(sizes)) > 0))
    if not len(keep_ids):
        return image.convert('RGBA'), {'removed_checker_pixels': 0, 'reason': 'no substantial artwork cores'}
    core = np.isin(labels, keep_ids)
    retained = ndi.binary_dilation(core, iterations=2) & alpha
    # Preserve the expected sticker count; do not turn separate stickers into one.
    final_labels, _ = ndi.label(retained, STRUCTURE)
    final_sizes = np.bincount(final_labels.ravel())
    found = int(np.sum(final_sizes[1:] > max(3000, alpha.size // 500)))
    if found < len(keep_ids):
        return image.convert('RGBA'), {'removed_checker_pixels': 0, 'reason': 'cores would merge'}
    removed = alpha & ~retained
    rgba[removed] = 0
    return Image.fromarray(rgba), {'removed_checker_pixels': int(removed.sum()), 'artwork_cores': len(keep_ids)}

def ensure_transparent(image):
    """Run background removal before any border analysis; never silently fall back to opaque."""
    rgba = np.asarray(image.convert('RGBA'))
    if np.mean(rgba[..., 3] == 0) >= .01:
        cleaned, recovery = remove_embedded_checker_remnants(image)
        return cleaned, {'background_preprocessing': 'already_transparent', 'checker_remnant_cleanup': recovery}
    kind = classify_background(rgba)[0]
    if kind in ('preserve', 'white'):
        try:
            converted, details = remove_solid_background(image)
        except ValueError:
            converted, details = remove_checkerboard(image, refine_edges=True)
    else:
        converted, details = remove_checkerboard(image, refine_edges=True)
    # Repair small cloud/ivory pinholes caused by checkerboard classification.
    # Only restore within a small closed foreground silhouette, using original RGB.
    if classify_background(np.array(image.convert('RGBA')))[0] == 'checkerboard':
        data=np.array(converted.convert('RGBA'))
        source=np.array(image.convert('RGBA'))
        mask=data[...,3]>96
        yy,xx=np.ogrid[-10:11,-10:11]
        disk=xx*xx+yy*yy<=100
        closed=ndi.binary_closing(mask,structure=disk)
        closed=ndi.binary_fill_holes(closed)
        restore=closed & ~mask
        labels0,areas0=label_components(mask)
        if len(areas0)>2:
            _,ind=ndi.distance_transform_edt(~mask,return_indices=True)
            nearest=labels0[tuple(ind)]
            competing=(ndi.maximum_filter(nearest,size=9)!=ndi.minimum_filter(nearest,size=9))
            restore &= ~competing
        data[restore,:3]=source[restore,:3]
        data[restore,3]=255
        converted=Image.fromarray(data)
        details['repaired_checkerboard_holes']=int(restore.sum())
    alpha = np.asarray(converted.getchannel('A'))
    if np.mean(alpha == 0) < .01:
        raise ReviewRequired('Automatic background removal did not create enough transparency; original unchanged')
    return converted, {'background_preprocessing': 'automatically_removed', 'background_removal': details}

def process_file(path, output_dir=None, border=6, background='auto', preview=False,
                 in_place=True, overwrite=False, mask_path=None, min_area=32,
                 max_trim=24, force=False, logo_path=None, logo_x='0px', logo_y='0px',
                 logo_width=None, logo_height=None, logo_anchor='top-left', logo_opacity=100,
                 debug=False, strip=16, edge_mode='replace', grid=None):
    path = Path(path)
    if path.suffix.lower() != '.png':
        raise ValueError('Only PNG inputs are supported')
    original_bytes = path.read_bytes()
    with Image.open(path) as opened:
        opened.load()
        original = opened.copy()
    mask = None
    if mask_path:
        with Image.open(mask_path) as opened:
            mask = opened.convert('L')
    prepared, prep_info = (original.convert('RGBA'), {'background_preprocessing': 'mask_supplied'}) if mask is not None else ensure_transparent(original)
    result, report, core = clean_image(prepared, border, background, mask,
                                       min_area, max_trim, force, strip, edge_mode, grid)
    report.update(prep_info)
    if logo_path:
        with Image.open(logo_path) as opened:
            result, logo_box = overlay_logo(result, opened, logo_x, logo_y,
                                            logo_width, logo_height, logo_anchor, logo_opacity)
        report['logo_box'] = logo_box
        report['status'] = 'logo-only' if report['status'] == 'preserved' else 'cleaned-with-logo'
    if result.size != original.size:
        raise RuntimeError('Canvas dimensions changed unexpectedly')
    report.update(input=str(path), input_sha256=hashlib.sha256(original_bytes).hexdigest())
    root = Path(output_dir) if output_dir else path.parent
    root.mkdir(parents=True, exist_ok=True)
    output = path if in_place else root / (path.stem + '-clean.png')
    preview_path = root / (path.stem + '-preview.png')
    report_path = root / (path.stem + '-report.json')
    targets = ([preview_path, report_path] if debug else [])
    if not preview and not in_place:
        targets.append(output)
    if not overwrite:
        for target in targets:
            if target.exists():
                raise FileExistsError(f'Output exists: {target}; use --overwrite')
    changed = report['status'] != 'preserved'
    if not preview and changed:
        if in_place:
            originals_dir = path.parent / '.originals'
            originals_dir.mkdir(exist_ok=True)
            # Move the source into .originals; restore it on any publication error.
            number = 1
            while True:
                suffix = '' if number == 1 else f'.{number}'
                backup = originals_dir / f'{path.stem}-orig{suffix}.png'
                if not backup.exists():
                    break
                number += 1
            # Reserve a complete, verified replacement BEFORE moving the original.
            fd, staged = tempfile.mkstemp(prefix='.border-cleanup-', suffix='.png', dir=path.parent)
            os.close(fd)
            try:
                result.save(staged, format='PNG')
                with Image.open(staged) as checked:
                    checked.load()
                    if not np.array_equal(np.asarray(checked),np.asarray(result)):
                        raise RuntimeError('Staged replacement failed pixel verification')
                os.replace(path, backup)
                try:
                    os.replace(staged, path)
                except Exception:
                    os.replace(backup, path)
                    raise
            finally:
                Path(staged).unlink(missing_ok=True)
            report['backup'] = str(backup)
        else:
            atomic_png(result, output, overwrite)
    elif not preview and not in_place:
        with output.open('wb' if overwrite else 'xb') as f:
            f.write(original_bytes)
    if debug:
        atomic_png(make_preview(original, result, core, path.name), preview_path, overwrite)
        report.update(preview=str(preview_path))
        with report_path.open('w' if overwrite else 'x') as f:
            json.dump(report, f, indent=2)
            f.write('\n')
    report.update(output=None if preview else str(output))
    return report

# Public pipeline: stages can run separately or as a complete workflow.
STAGES = ('background', 'strip', 'border', 'separate', 'cleanup', 'polish')

def run_stage(image, step, border=5, gap=5, max_trim=24, grid=None, verbose=None):
    log = verbose or (lambda message: None)
    from silhouette import (find_silhouettes, object_mask, strip_owner_rims, stripped_rim_residue,
                            white_fringe_mask)

    rgba = np.array(image.convert('RGBA'))
    mask = rgba[..., 3] > 0
    if step == 'polish':
        from border_polish import polish_sheet

        polished, details = polish_sheet(rgba, border, gap, max_trim)
        log(f"Polished {details['polished_pixels']:,} outer border pixels")
        return Image.fromarray(polished), details
    if step == 'background':
        log('Background: identifying transparency/checkerboard/solid background')
        if (rgba[..., 3] < 96).mean() > .035:
            alpha_edge = edge_pixels(rgba[..., 3])
            if (alpha_edge < 96).mean() > .58:
                return Image.fromarray(rgba), {'stage': 'background', 'background': 'source_alpha'}
        keep, kind = object_mask(rgba)
        rgba[~keep] = 0
        return Image.fromarray(rgba), {'stage': 'background', 'background': kind}
    if not mask.any():
        raise ValueError('No visible artwork remains. Check the background removal output.')
    if step == 'cleanup':
        from border_polish import pale_edge_ridges

        rgb = rgba[..., :3]
        pale = (rgb.max(axis=2) >= 185) & (np.ptp(rgb, axis=2) <= 55)
        removed = (white_fringe_mask(rgba) | pale_edge_ridges(rgba)) & pale
        pixels = int(removed.sum())
        rgba[removed] = 0
        log(f'Removed {pixels:,} pixels of exterior pale residue')
        return Image.fromarray(rgba), {'stage': 'cleanup', 'white_fringe_pixels_removed': pixels}
    if step == 'strip':
        log(f'Strip: removing old perimeter material (maximum {max_trim}px)')
        if max_trim == 0:
            return Image.fromarray(rgba), {'stage': 'strip', 'max_trim_px': 0,
                                           'removed_white_borders': [], 'removed_detached_rings': 0}
        try:
            silhouette, segmentation, _ = find_silhouettes(rgba, grid)
            detect_tinted = segmentation['background'] == 'source_alpha'
        except ValueError:
            # A single large sticker may fill the canvas and still have
            # enough of its exterior visible for strip-only to work.
            silhouette = rgba[..., 3] >= 96
            detect_tinted = False
        owners, _ = label_components(silhouette)
        rims, replaced = strip_owner_rims(rgba, owners, max_trim, detect_tinted=detect_tinted)
        trimmed_labels = [item['source_label'] for item in replaced]
        has_rim = np.isin(owners, trimmed_labels)
        # A weak-alpha pixel outside the owner mask may be on a nearby bare
        # sticker. Only clear it when it is away from an unverified contour.
        unverified = (owners > 0) & ~has_rim
        fringe_allowed = has_rim | ((owners == 0) & ~ndi.binary_dilation(unverified, STRUCTURE, iterations=3))
        vicinity = ndi.binary_dilation(rims, STRUCTURE, iterations=2)
        fringe = vicinity & fringe_allowed & (rgba[..., 3] < 96)
        labels, _ = label_components(rgba[..., 3] >= 96)
        removed_rings = 0
        for index, box in enumerate(ndi.find_objects(labels), 1):
            piece = labels[box] == index
            envelope = ndi.binary_fill_holes(piece)
            thickness = ndi.distance_transform_edt(np.pad(piece, 1)).max()
            if thickness <= min(3, max_trim) and piece.sum() < envelope.sum() * .18:
                rims[box] |= piece
                removed_rings += 1
        if not (mask & ~rims & ~fringe).any():
            raise ValueError('Stripping would remove all visible artwork')
        rgba[rims | fringe] = 0
        residue_pixels = 0
        if replaced:
            # Revisit only the area of a confirmed rim on this pass. Repeated
            # calls with no remaining rim should leave bare artwork alone.
            sampled = [item['source_label'] for item in replaced if any(
                item.get(key) for key in ('sampled_white_rim_pixels', 'sampled_ivory_rim_pixels',
                                          'printed_keyline_rim_pixels', 'partial_pale_rim_pixels',
                                          'neutral_paper_rim_pixels', 'uniform_alpha_rim_pixels'))]
            use_legacy = ~np.isin(owners, sampled)
            legacy = rims & use_legacy
            vicinity = ndi.binary_dilation(legacy, STRUCTURE, iterations=min(3, max_trim))
            residue = stripped_rim_residue(rgba, vicinity) & use_legacy & fringe_allowed
            rgba[residue] = 0
            residue_pixels = int(residue.sum())
            log(f'Strip: removed {residue_pixels:,} pixels of leftover rim fringe')
        review = cleanup_review({'replaced_white_borders': replaced})
        untrimmed = [index for index in range(1, owners.max() + 1)
                     if index not in trimmed_labels]
        if untrimmed:
            log(f'Strip: no verified rim on {len(untrimmed)} sticker(s)')
        return Image.fromarray(rgba), {'stage': 'strip', 'removed_detached_rings': removed_rings,
                                       'removed_white_borders': replaced, 'max_trim_px': max_trim,
                                       'removed_rim_fringe_pixels': residue_pixels,
                                       'stickers_without_verified_rim': untrimmed, 'review_note': review}
    if step == 'border':
        log(f'Border: adding {border}px pure-white die-cut outlines')
        if border == 0:
            return Image.fromarray(rgba), {'stage': 'border', 'border_px': 0}
        if mask.all():
            raise ValueError('Adding a border needs a transparent background. Run --background-only first.')
        labels, _ = label_components(mask)
        owners = labels.copy()
        height, width = mask.shape
        for index, box in enumerate(ndi.find_objects(labels), 1):
            y, x = box
            local_y = slice(max(0, y.start - border), min(height, y.stop + border))
            local_x = slice(max(0, x.start - border), min(width, x.stop + border))
            region = np.s_[local_y, local_x]
            envelope = ndi.binary_fill_holes(labels[region] == index)
            ring = ndi.binary_dilation(envelope, STRUCTURE, iterations=border) & ~envelope
            if (owners[region][ring] != 0).any():
                raise ValueError('Adding a border would join stickers. Run full cleanup to make room.')
            owners[region][ring] = index
            rgba[region][ring] = 255
        return Image.fromarray(rgba), {'stage': 'border', 'border_px': border}
    if step == 'separate':
        log(f'Separate: targeting {gap}px transparent gaps (minimum 3px)')
        labels, areas = label_components(mask)
        if grid:
            owners = _grid_owners(rgba, mask, *grid)
        else:
            owners = labels.astype(np.int16)
            if len(areas) <= 2:
                raise ValueError('Only one connected region detected; cannot infer touching sticker boundaries. Retry with --grid CxR.')
        _, idx = ndi.distance_transform_edt(owners == 0, return_indices=True)
        nearest = owners[tuple(idx)]
        radius = max(2, (gap + 1)//2)
        low = ndi.minimum_filter(nearest, size=2*radius+1, mode='nearest')
        high = ndi.maximum_filter(nearest, size=2*radius+1, mode='nearest')
        cut = (low != high) & mask
        rgba[cut] = 0
        return Image.fromarray(rgba), {'stage':'separate','cut_pixels':int(cut.sum()),'target_gap_px':gap}
    raise ValueError('Unknown stage: '+step)


# Build 018: split existing-alpha sticker sheets by their actual narrow gutters.
def _silhouette_split_alpha(original, grid, gap=5, border=5):
    """Recover ownership from *alpha silhouettes*, not RGB or white-pixel tests.

    Erosion exposes separate sticker bodies where thin outlines have joined.
    Reconstruction assigns the complete original alpha to the nearest body.
    Refuse if a safe, narrow, rim-only separation cannot be found.
    """
    from skimage.segmentation import watershed
    h,w=original.shape[:2]
    mask=original[...,3]>96
    expected=grid[0]*grid[1]
    if not .08<mask.mean()<.94:
        raise ValueError('No usable existing-alpha silhouette')
    # Prefer the smallest erosion that produces exactly the requested bodies.
    markers=None
    for depth in range(1,25):
        shrunk=ndi.binary_erosion(mask,iterations=depth,border_value=0)
        labels,n=ndi.label(shrunk,np.ones((3,3),bool))
        areas=np.bincount(labels.ravel())
        good=[i for i in range(1,len(areas)) if areas[i]>1800]
        if len(good)==expected:
            markers=np.zeros(mask.shape,np.int16)
            for i,k in enumerate(good,1): markers[labels==k]=i
            break
    if markers is None:
        raise ValueError(f'Could not recover {expected} independent alpha-silhouette cores without cutting artwork')
    distance=ndi.distance_transform_edt(mask)
    ownership=watershed(-distance,markers,mask=mask)
    if len(np.unique(ownership))-1!=expected:
        raise ValueError('Silhouette reconstruction lost a sticker')
    edge=np.zeros(mask.shape,bool)
    for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
        shifted=np.roll(ownership,(dy,dx),(0,1))
        edge|=(ownership>0)&(shifted>0)&(ownership!=shifted)
    seam=ndi.binary_dilation(edge,iterations=gap,structure=np.ones((3,3),bool))&mask
    # A separator is safe only in the thin connecting necks. No global
    # whiteness-based deletion: white and black are both valid artwork colors.
    thick=seam & (distance>max(7,depth+3))
    if thick.sum()>max(15,int(seam.sum()*.015)):
        raise ValueError(f'Separator crosses {int(thick.sum())} deep silhouette pixels; original unchanged')
    out=original.copy()
    out[~mask]=0
    out[seam]=0
    out[...,3]=np.where(out[...,3]>96,255,0).astype(np.uint8)
    labs,n=ndi.label(out[...,3]>0,np.ones((3,3),bool))
    sizes=np.bincount(labs.ravel())[1:]
    if sum(sizes>1800)!=expected:
        raise ValueError(f'Silhouette split yielded {sum(sizes>1800)} stickers, expected {expected}')
    # Verify 5 empty pixels, including diagonal neighbors.
    major=np.flatnonzero(np.r_[False,sizes>1800])
    for k in major:
        nearby=ndi.binary_dilation(labs==k,iterations=gap,structure=np.ones((3,3),bool))
        if np.any(nearby&(labs!=k)&np.isin(labs,major)):
            raise ValueError('Silhouette split does not provide required transparent clearance')
    return Image.fromarray(out),{'sticker_count':expected,'separated_components':expected,'interior_deleted_pixels':int(thick.sum()),'gutter_removed_pixels':int(seam.sum()),'background':{'segmentation':'alpha_silhouette_reconstruction','erosion_depth':depth},'border_px':'existing rim retained','preferred_gap_px':gap,'status':'cleaned'},mask&~seam

def _grid_split_alpha(original, grid, gap=5, border=5):
    """Watershed labels from grid-local sticker centers, then split only neutral rims.

    This is deliberately conservative: any colored interior along a proposed
    seam causes a failure, rather than destroying art to force a count.
    """
    from skimage.segmentation import watershed
    h,w=original.shape[:2]; cols,rows=grid
    alpha=original[...,3]>96
    if alpha.mean()<.12 or alpha.mean()>.95:
        raise ValueError('Existing alpha does not describe a usable sticker silhouette')
    # Local peaks in the distance-to-transparency map are robust against
    # checkerboard scale, thin touching rims, and black background RGB.
    distance=ndi.distance_transform_edt(alpha)
    markers=np.zeros((h,w),np.int32)
    for r in range(rows):
        for c in range(cols):
            x0=int(c*w/cols);x1=int((c+1)*w/cols)
            y0=int(r*h/rows);y1=int((r+1)*h/rows)
            # Restrict to the central 70% of each cell so a neighbor's
            # protruding border cannot steal the marker.
            xx0=x0+int((x1-x0)*.15);xx1=x1-int((x1-x0)*.15)
            yy0=y0+int((y1-y0)*.15);yy1=y1-int((y1-y0)*.15)
            tile=distance[yy0:yy1,xx0:xx1]
            if not tile.size or tile.max()<12:
                raise ValueError(f'No substantial sticker interior in grid cell {c+1},{r+1}')
            iy,ix=np.unravel_index(np.argmax(tile),tile.shape)
            y=yy0+iy;x=xx0+ix
            markers[y,x]=r*cols+c+1
    # Elevation favors existing transparent gutters and low-distance necks.
    # Compactness prevents an individual marker from claiming distant stickers.
    ownership=watershed(-distance,markers,mask=alpha,compactness=.015)
    if len(set(np.unique(ownership))- {0}) != cols*rows:
        raise ValueError('Grid markers did not reach every sticker')
    # Build a thin separator along label boundaries, taking from old rims.
    edge=np.zeros_like(alpha)
    for dy,dx in ((1,0),(0,1)):
        shifted=np.roll(ownership,(dy,dx),(0,1))
        edge |= (ownership>0)&(shifted>0)&(ownership!=shifted)
    # Keep at least five fully transparent pixels between any two labels.
    # Dilating the seam removes only pixels near an actual label boundary.
    seam=ndi.binary_dilation(edge,iterations=(gap+1)//2,structure=np.ones((3,3),bool))&alpha
    rgb=original[...,:3].astype(np.int16)
    spread=np.ptp(rgb,axis=2)
    neutral_white=(rgb.min(axis=2)>190)&(spread<32)
    neutral_dark=(rgb.max(axis=2)<28)
    unsafe=seam&~(neutral_white|neutral_dark)
    if unsafe.sum()>max(30,int(seam.sum()*.07)):
        raise ValueError(f'Proposed gutter crosses {int(unsafe.sum())} colored artwork pixels; original unchanged')
    # White artwork is not transparency. If a proposed cut removes a large
    # opaque-white region, refuse rather than silently deleting lettering.
    opaque_white = alpha & (rgb.min(axis=2) >= 225) & (spread <= 24)
    white_cut = seam & opaque_white
    white_interior = white_cut & ndi.binary_erosion(alpha, iterations=4)
    if white_interior.sum() > max(12, int(alpha.sum() * .00002)):
        raise ValueError(f'Proposed gutter would erase {int(white_interior.sum())} opaque-white interior pixels; original unchanged')
    # Preserve every non-seam source pixel, including all enclosed ivory text.
    output=original.copy()
    output[seam]=0
    output[~alpha]=0
    output[...,3]=np.where(output[...,3]>96,255,0).astype(np.uint8)
    labs,n=ndi.label(output[...,3]>0,np.ones((3,3)))
    areas=np.bincount(labs.ravel())[1:]
    substantial=sum(areas>2500)
    if substantial!=cols*rows:
        raise ValueError(f'Gutter split produced {substantial} stickers, expected {cols*rows}; original unchanged')
    # Verify actual clearance, including diagonal contacts.
    for k in range(1,n+1):
        if areas[k-1]<2500:continue
        nearby=ndi.binary_dilation(labs==k,iterations=gap,structure=np.ones((3,3),bool))
        if np.any(nearby&(labs!=0)&(labs!=k)&(np.isin(labs,np.flatnonzero(np.r_[False,areas>2500])))):
            raise ValueError('Gutter is narrower than five pixels')
    return Image.fromarray(output),{'sticker_count':cols*rows,'separated_components':substantial,'interior_deleted_pixels':int(unsafe.sum()),'gutter_removed_pixels':int(seam.sum()),'background':{'segmentation':'existing_alpha_grid_watershed'},'border_px':'existing rim retained','preferred_gap_px':gap,'status':'cleaned'},alpha&~seam

# SAFETY PATCH: mask-based, interior-protecting pipeline.
def protected_cleanup(image, border=5, gap=5, max_trim=24, grid=None, log=None):
    from layout_segmentation import layout_cleanup
    from ribbon_segmentation import segment_colored_rims
    original_rgba=np.asarray(image.convert("RGBA"))
    # First prefer the lossless route when alpha already separates stickers.
    # This avoids the destructive white/transparent classification entirely.
    if np.mean(original_rgba[...,3]<96)>.06:
        from alpha_preserve import preserve_existing_alpha
        try:
            # Two huge connected regions on a wide sheet are not two stickers.
            # They are usually whole rows of touching stickers.
            return preserve_existing_alpha(image,gap=gap,border=border,min_expected=(grid[0]*grid[1] if grid else (4 if image.width>image.height*1.3 else 2)))
        except ValueError as exc:
            (log or (lambda s:None))(f"Lossless alpha route unavailable: {exc}")
    if np.mean(original_rgba[...,3]<96)<.01:
        kind, _levels = classify_background(original_rgba)
        if kind == "checkerboard" or (grid is None and np.mean(np.ptp(original_rgba[...,:3],axis=2)>35)>.10):
            try:
                return segment_colored_rims(image,gap=gap,border=border)
            except ValueError as exc:
                (log or (lambda s:None))(f"Colored-rim contours unavailable: {exc}; trying legacy fallback")
    if np.mean(original_rgba[...,3]<96)>.06:
        
        cleaned, details = layout_cleanup(image, grid=grid or (4,2), gap=gap, border=border)
        details.setdefault('separated_components',details['sticker_count'])
        return cleaned,details,original_rgba[...,3]>96

    log = log or (lambda s: None)
    original = np.array(image.convert('RGBA'))
    if np.mean(original[...,3]<96)>.06:
        inferred = grid
        if inferred is None:
            # Standard landscape sheet; 3x3 is reserved for approximately
            # square 9-sticker layouts, otherwise the common 4x2.
            inferred=(4,2)
        try:
            try:
                return _grid_split_alpha(original,inferred,gap=gap,border=border)
            except ValueError as primary_exc:
                log(f'Grid-rim split unavailable: {primary_exc}; trying silhouette reconstruction')
                return _silhouette_split_alpha(original,inferred,gap=gap,border=border)
        except ValueError as exc:
            log(f'Existing-alpha grid split unavailable: {exc}; trying protected-core segmentation')
    rgba = original.copy()
    if np.mean(rgba[...,3] == 0) < .01:
        kind, levels = classify_background(rgba)
        if kind == 'checkerboard':
            log('Background: checkerboard detected; preserve artwork seeds and ignore neutral grid')
            bginfo = {'segmentation':'checkerboard_protected_core', 'levels':levels}
        else:
            log('Background: edge-connected solid color flood')
            try:
                converted, bginfo = remove_solid_background(image)
                rgba = np.array(converted)
            except ValueError as exc:
                log(f'Background: solid-color test failed ({exc}); trying protected-core pattern fallback')
                bginfo = {'segmentation':'nonuniform_background_protected_core', 'solid_detection_error':str(exc)}
    else:
        bginfo = {'segmentation':'existing_alpha_plus_protected_core'}
    rgb=original[...,:3].astype(np.int16)
    alpha=rgba[...,3]>16
    spread=np.ptp(rgb,axis=2)
    # Dark/chromatic artwork is a strong seed. Neutral checkerboard is not.
    seed=alpha & ((rgb.max(axis=2)<110) | (spread>24))
    log('Segmentation: identifying colored/dark artwork cores')
    seed=ndi.binary_closing(seed,iterations=5)
    seed=ndi.binary_fill_holes(seed)
    labels, n=ndi.label(seed,STRUCTURE)
    areas=np.bincount(labels.ravel())
    good=[i for i in range(1,len(areas)) if areas[i]>max(5000,seed.size//500)]
    if grid:
        # Do not permit automatic carving through artwork for joined components.
        if len(good)!=grid[0]*grid[1]:
            raise ValueError(f'Protected artwork has {len(good)} regions, but grid specifies {grid[0]*grid[1]}. Refusing to cut through protected interiors.')
    if not 2<=len(good)<=30:
        raise ValueError(f'Could identify only {len(good)} separate protected artwork cores. Refusing to carve through sticker interiors; original unchanged.')
    log(f'Protected {len(good)} individual sticker interiors')
    h,w=seed.shape
    # Each artwork core is filled; interior alpha is never changed based on pixel color.
    cores=np.zeros((h,w),np.int16)
    for k,i in enumerate(good,1):
        component=labels==i
        # Fill any internal holes while respecting outer shape.
        component=ndi.binary_fill_holes(component)
        # Strip neutral-white outer cut lines before rebuilding the border.
        # Interior whites are recovered by hole filling, never color-erased.
        neutral_white=(np.ptp(rgb,axis=2)<=12)&(rgb.min(axis=2)>=235)
        artwork=component & ~neutral_white
        if artwork.sum() >= component.sum()*.65:
            artwork=ndi.binary_fill_holes(artwork)
            if artwork.sum() >= component.sum()*.80:
                component=artwork
        # Remove thin exterior whiskers from old cut lines. Opening affects
        # only the outer silhouette; the enclosed artwork remains untouched.
        opened=ndi.binary_opening(component, structure=np.ones((3,3),bool), iterations=2)
        if opened.sum() >= component.sum()*.97:
            component=ndi.binary_fill_holes(opened)
        cores[component]=k
    # Grow each core through any remaining exterior rim, but exclude neutral checkerboard.
    # Border normalization can sacrifice a few outer pixels, not interior ones.
    coremask=cores>0
    output=np.zeros_like(original)
    output[coremask]=original[coremask]
    output[coremask,3]=255
    # Allocate border pixels to a single sticker and reserve a transparent
    # channel against every other protected core. Unioning all dilations first
    # used to bridge neighboring stickers, even when their cores were separate.
    rings=np.zeros((h,w),bool)
    for k in range(1,len(good)+1):
        region=cores==k
        others=coremask & ~region
        yy,xx=np.where(region)
        y0=max(0,int(yy.min())-border-gap-2);y1=min(h,int(yy.max())+border+gap+3)
        x0=max(0,int(xx.min())-border-gap-2);x1=min(w,int(xx.max())+border+gap+3)
        sl=np.s_[y0:y1,x0:x1]
        local=region[sl]
        dist_own=ndi.distance_transform_edt(~local)
        dist_other=ndi.distance_transform_edt(~others[sl])
        # Reserve at least `gap` empty pixels even if another sticker also
        # grows a border. The conservative clearance is preferable to a join.
        candidate=(~local)&(dist_own<=border)&(dist_other>border+gap)
        candidate &= ~coremask[sl]
        rings[sl] |= candidate
    output[rings]=(255,255,255,255)
    log(f'Border clearance: reserved {gap}px gutter between sticker ownership regions')
    # Confirm all source opaque pixels safely inside the protected cores survive.
    lost=coremask & (output[...,3]==0)
    if lost.any():raise RuntimeError(f'Interior preservation failed: {int(lost.sum())} protected pixels deleted')
    # Check independent output components, no detached fragments.
    outmask=output[...,3]>0
    labs,counts=label_components(outmask)
    large=sum(c>300 for c in counts[1:])
    # Small detached satellite art (e.g. a coin or shadow) is not an extra sticker.
    # Connect it to the nearest major silhouette with a narrow white bridge,
    # rather than rejecting the entire sheet or deleting the fragment.
    satellite_warnings=[]
    if large>=len(good):
        big_ids=[i for i in range(1,len(counts)) if counts[i]>max(2500,seed.size//600)]
        satellites=[i for i in range(1,len(counts)) if 100<counts[i]<=max(2500,seed.size//600)]
        if len(big_ids)==len(good) and satellites:
            from PIL import ImageDraw
            canvas=Image.fromarray(output)
            draw=ImageDraw.Draw(canvas)
            for sid in satellites:
                sat=labs==sid
                # Compute closest pair of points between the satellite and any major silhouette.
                main=np.isin(labs,big_ids)
                distances,nearest=ndi.distance_transform_edt(~main,return_indices=True)
                ys,xs=np.where(sat)
                k=int(np.argmin(distances[ys,xs])); y,x=int(ys[k]),int(xs[k])
                d=float(distances[y,x]); ty,tx=int(nearest[0,y,x]),int(nearest[1,y,x])
                if d>45: raise ValueError(f'Detached artwork satellite {sid} is {d:.1f}px from nearest sticker; cannot safely attach')
                draw.line([(x,y),(tx,ty)],fill=(255,255,255,255),width=3)
                satellite_warnings.append(f'{int(counts[sid])}px satellite connected with {d:.1f}px white bridge near ({x},{y})')
            output=np.asarray(canvas).copy()
            labs,counts=label_components(output[...,3]>0)
            large=sum(c>300 for c in counts[1:])
    if large!=len(good):
        raise ValueError(f'Output has {large} substantial components, expected {len(good)}; refusing to publish. Original unchanged.')
    return Image.fromarray(output),{'sticker_count':len(good),'separated_components':large,'protected_pixels':int(coremask.sum()),'interior_deleted_pixels':0,'background':bginfo,'border_px':border,'preferred_gap_px':gap,'status':'cleaned', **({'warning':'Possible artwork alteration: '+ '; '.join(satellite_warnings)+'. Inspect output.'} if satellite_warnings else {})},coremask

def cleanup_review(details, minimum_pixels=150):
    changes = []
    if apparent_count := details.get('apparent_sticker_count'):
        changes.append(f'Some stickers may still be joined ({apparent_count} apparent designs in '
                       f'{details["sticker_count"]} connected shapes). Check the sticker count and outlines')
    pale_join = details.get('separation_needs_review')
    if pale_join:
        changes.append('Cleanup separated several joined stickers using pale edges')
    rim_only = details.get('separation_rim_only_pixels', 0)
    seam = details.get('separation_seam_pixels', 0) - rim_only
    artwork = details.get('separation_artwork_pixels', 0)
    omitted = details.get('source_deep_pixels_omitted', 0)
    if rim_only and not seam:
        omitted -= min(rim_only, details.get('source_deep_pale_pixels_omitted', 0))
    affected = max(artwork, omitted, details.get('guided_trim_pixels', 0))
    if artwork or affected >= minimum_pixels:
        changes.append(f'Artwork may have changed near an edge or join ({affected:,} pixels flagged)')
    inferred_gap = details.get('separation_inferred_gap') or (
        details.get('separation_seam_pixels', 0) and details.get('background') != 'source_alpha')
    if inferred_gap:
        changes.append('Cleanup split stickers where it could not confirm a gap')
    elif seam and not pale_join:
        changes.append('Cleanup separated touching or overlapping stickers')
    if seam or inferred_gap or pale_join:
        changes.append('Check the sticker count and artwork on both sides of the cut')
    bridge = details.get('bridge_pixels', 0)
    if bridge >= minimum_pixels:
        changes.append(f'Cleanup added white bridges to detached pieces ({bridge:,} pixels)')
    if details.get('reconstructed_pale_contours'):
        changes.append('Cleanup reconstructed some pale edges')
    if any(rim.get('baked_paper_pixels') for rim in details.get('replaced_white_borders', [])):
        changes.append('Cleanup trimmed an inferred cream halo near the artwork')
    tinted = sum(bool(rim.get('tinted_rim_pixels')) for rim in details.get('replaced_white_borders', []))
    if tinted:
        changes.append(f'Cleanup converted suspected non-white die-cut borders on {tinted} sticker(s). Visually check the ribbon and artwork edges')
    if changes:
        return '. '.join(changes) + '. Inspect the result before printing.'
    return None


def cleanup_stamp(image, border, gap, max_trim, grid, anchors, review=None):
    """Bind a completed full pass to these pixels and cleanup settings."""
    # Change the stamp format version when older output must be reprocessed.
    settings = json.dumps([3, image.size, border, gap, max_trim, grid, anchors, review])
    digest = hashlib.sha256(settings.encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def execute_pipeline(image, steps, border, gap, max_trim, grid, log, anchors=None):
    current = image.convert('RGBA')
    report = {'stages':[]}
    prior_review = current.info.get('stixcut-review')
    if steps == ['all'] and current.info.get('stixcut-cleanup') == cleanup_stamp(
            current, border, gap, max_trim, grid, anchors, prior_review):
        _, count = ndi.label(np.asarray(current)[..., 3] > 0, STRUCTURE)
        log(f'Verification: already cleaned with these settings, {count} separated stickers')
        details = {'background': 'source_alpha', 'sticker_count': count,
                   'separated_components': count, 'separation_pixels': 0,
                   'separation_seam_pixels': 0, 'separation_artwork_pixels': 0,
                   'replaced_white_borders': [], 'retained_artwork_rgba_preserved': True}
        if prior_review:
            details['review_note'] = prior_review
        return current, {'stages': [{'stage': 'normalize', 'details': details}], 'unchanged': True}
    for step in steps:
        log('Starting '+step)
        if step == 'all':
            prepared = current
            report['stages'].append({'stage':'background','method':'protected mask segmentation'})
            log('Background: isolate stickers and clear the exterior')
            from border_polish import finished_white_sheet, pale_edge_ridges
            from silhouette import prepare_tiles, stray_margin_lines
            rgba = np.asarray(prepared)
            finished = finished_white_sheet(rgba, border, max_trim) if grid is None and anchors is None else None
            if finished is not None:
                labels, count, rim_pixels = finished
                rendered, details = arrange(rgba, labels > 0, border=0, gap=gap)
                for action in details['border_actions']:
                    action.update(action='keep', reason='verified smooth white rim at the requested width')
                details.update(background='source_alpha', sticker_count=count, separated_components=count,
                               separation_pixels=0, separation_seam_pixels=0, separation_artwork_pixels=0,
                               replaced_white_borders=[], stickers_without_verified_rim=[],
                               white_border_pixels=rim_pixels)
                report['stages'].append({'stage':'normalize','details':details})
                current = Image.fromarray(rendered)
                log(f'Verification: kept {count} stickers with finished white rims')
                log('Completed '+step)
                continue
            lines = stray_margin_lines(rgba[..., 3])
            ridges = pale_edge_ridges(rgba, margin=1) if (rgba[..., 3] == 0).any() else np.zeros_like(lines)
            if (lines | ridges).any():
                rgba = rgba.copy()
                rgba[lines | ridges] = 0
            core, details, pieces = prepare_tiles(rgba, grid=grid, anchors=anchors, max_trim=max_trim)
            if ridges.any():
                details['pale_edge_ridge_pixels_removed'] = int(ridges.sum())
            if lines.any():
                details['stray_margin_line_pixels_removed'] = int(lines.sum())
            reuse_borders = details['background'] == 'source_alpha' and not details.get('removed_baked_dark_gutters')
            if not reuse_borders:
                rgba = np.where(core[..., None], rgba, 0)
            log(f'Border: inspect existing rims, polish ragged edges, or rebuild at {border}px')
            log(f'Separate: target {gap}px transparent clearance, minimum 3px')
            contour_scale = 3.2 if details['background'] == 'pale_checkerboard' else 1.6
            # A complete set of old rims and no cut through the artwork are
            # evidence that the original contours can guide a safe redraw.
            redraw_source_contours = (reuse_borders and not details['separation_pixels'] and
                                      len(details['replaced_white_borders']) == details['sticker_count'])
            tinted_rims = {rim['source_label'] for rim in details['replaced_white_borders']
                           if rim.get('tinted_rim_pixels')}
            source_rim_reasons = {
                rim['source_label']: reason
                for rim in details['replaced_white_borders']
                for key, reason in (('off_white_rim_pixels', 'off-white rim over a dark keyline'),
                                    ('printed_keyline_rim_pixels', 'pale rim traced to the printed keyline'),
                                    ('partial_pale_rim_pixels', 'pale rim on supported sides'),
                                    ('neutral_paper_rim_pixels', 'neutral rim outside the tinted paper'),
                                    ('uniform_alpha_rim_pixels', 'uniform rim measured from the transparent contour'),
                                    ('layered_rim_pixels', 'layered or uneven exterior rim'),
                                    ('rim_fringe_pixels', 'pale fringe under the old rim'))
                if rim.get(key)
            }
            nudge_rim_joins = (details['separation_seam_pixels'] > 0 and
                               details['separation_seam_pixels'] == details['separation_rim_only_pixels'])
            try:
                rendered, layout = arrange(rgba, core, border=border, gap=gap, pieces=pieces,
                                           reuse_borders=reuse_borders,
                                           redraw_source_contours=redraw_source_contours,
                                           replace_tinted_rims=tinted_rims,
                                           source_rim_reasons=source_rim_reasons,
                                           contour_scale=contour_scale, nudge_rim_joins=nudge_rim_joins)
            except ReviewRequired:
                if gap == 3:
                    raise
                log('Preferred clearance could not fit. Retrying with 3px transparent gutters')
                rendered, layout = arrange(rgba, core, border=border, gap=3, pieces=pieces,
                                           reuse_borders=reuse_borders,
                                           redraw_source_contours=redraw_source_contours,
                                           replace_tinted_rims=tinted_rims,
                                           source_rim_reasons=source_rim_reasons,
                                           contour_scale=contour_scale, nudge_rim_joins=nudge_rim_joins)
            details.update(layout)
            identified_rims = {item['source_label'] for item in details['replaced_white_borders']}
            details['stickers_without_verified_rim'] = [
                item['source_label'] for item in layout['placements'] if item['source_label'] not in identified_rims
            ]
            redrawn = {item['source_label'] for item in layout['border_actions'] if item['action'] in ('redraw', 'none')}
            details['replaced_white_borders'] = [rim for rim in details['replaced_white_borders']
                                                  if rim['source_label'] in redrawn]
            details['separated_components'] = ndi.label(rendered[..., 3] > 0, STRUCTURE)[1]
            if details['sticker_count'] != details['separated_components']:
                raise RuntimeError('Final layout changed the sticker count')
            review = cleanup_review(details)
            if review:
                details['review_note'] = review
            report['stages'].append({'stage':'normalize','details':details})
            current = Image.fromarray(rendered)
            log(f"Verification: {details['sticker_count']} stickers, {details['separated_components']} separated components")
        else:
            current, details = run_stage(current,step,border,gap,max_trim,grid,log)
            report['stages'].append({'stage':step,'details':details})
        log('Completed '+step)
    if steps in (['all'], ['polish'], ['strip']) and current.size == image.size:
        before, after = np.asarray(image.convert('RGBA')), np.asarray(current)
        visible = (before[..., 3] > 0) | (after[..., 3] > 0)
        report['unchanged'] = bool(np.array_equal(before[visible], after[visible]))
    current.info.pop('stixcut-review', None)
    if steps == ['all']:
        review = report['stages'][-1]['details'].get('review_note')
        current.info['stixcut-cleanup'] = cleanup_stamp(current, border, gap, max_trim, grid, anchors, review)
        if review:
            current.info['stixcut-review'] = review
    else:
        current.info.pop('stixcut-cleanup', None)
    return current,report


def cleanup_command(path, flags):
    script = Path(__file__).resolve()
    script_arg = script.name if script.parent == Path.cwd() else str(script)
    executable = Path(sys.executable)
    if executable.is_relative_to(Path.cwd()):
        executable = Path('.') / executable.relative_to(Path.cwd())
    relative_path = os.path.relpath(path)
    input_arg = min(str(path), relative_path, key=len)
    separator = ['--'] if input_arg.startswith('-') else []
    return shlex.join([str(executable), script_arg, *flags, *separator, input_arg])


def print_cleanup_plan(path, output, args, step):
    display_path = path if path is not None else Path('sheet.png')
    print(f'PLAN ONLY: {display_path} (no files changed)')
    actions = {
        'background': ('Make the sheet background transparent.', ['--background-only']),
        'strip': (f'Remove detected old rims up to {args.max_trim}px.',
                  ['--strip-only', '--max-trim', str(args.max_trim)]),
        'cleanup': ('Remove leftover pale fringe and specks.', ['--cleanup']),
        'separate': ('Open a transparent gap between neighboring stickers if needed.',
                     ['--separate-only', '--gap', str(args.gap)]),
        'border': (f'Add a {args.border}px white rim to each sticker.', ['--border-only', '--border', str(args.border)]),
        'polish': ('Smooth existing white rims in place on a transparent sheet.',
                   ['--polish-only', '--border', str(args.border), '--gap', str(args.gap),
                    '--max-trim', str(args.max_trim)]),
    }
    if args.grid:
        for stage in ('strip', 'separate'):
            actions[stage][1].extend(['--grid', args.grid])
    if args.measure_border:
        print('  Measure the existing white rims. This only reads the image.')
        print(f'  {cleanup_command(display_path, ["--measure-border"])}')
        return

    output_flags = []
    for flag, enabled in (('--copy', args.copy), ('--debug', args.debug), ('--verbose', args.verbose)):
        if enabled:
            output_flags.append(flag)
    if step == 'all':
        flags = ['--border', str(args.border), '--gap', str(args.gap), '--max-trim', str(args.max_trim)]
        if args.grid:
            flags.extend(['--grid', args.grid])
        if args.anchors:
            flags.extend(['--anchors', args.anchors])
        print('  Default cleanup runs in this order')
        print('    1. Identify the background and sticker shapes. Mask out the background before rim work.')
        print('    2. Inspect each rim. Keep a clean rim, smooth it, or strip and rebuild it.')
        print(f'    3. Lay out the stickers with a {args.gap}px preferred gap and verify the 7:4 canvas and cut shapes.')
        print('    4. Save the verified PNG.')
        print(f'  Run the full cleanup\n    {cleanup_command(display_path, flags + output_flags)}')
        print('  Standalone passes for rebuilding rims on a working copy')
        work = display_path.with_name(display_path.stem + '-clean.png')
        for number, stage in enumerate(('background', 'strip', 'cleanup', 'separate', 'border', 'polish'), 1):
            action, flags = actions[stage]
            target = display_path if stage == 'background' else work
            if stage == 'background':
                flags = flags + ['--copy']
            print(f'    {number}. {action}\n       {cleanup_command(target, flags)}')
        print('  Use only the passes you need. They keep the canvas size and lack the full layout verification.')
        print('  Run separation before adding a rim when space is tight. Use full cleanup if the new rims would touch.')
        if args.anchors:
            print('  Sticker-center anchors apply to full cleanup.')
    else:
        action, flags = actions[step]
        print(f'  1. {action}\n     {cleanup_command(display_path, flags + output_flags)}')
        print('  2. Save the PNG at its current canvas size.')
    if output is not None:
        print(f'  Destination: {output}')
        if args.copy:
            print('  Save as a copy. The command stops if the destination already exists.')
        else:
            print('  Save a backup in .originals/ before replacing an input that needs changes.')
        if args.debug:
            print(f'  Write the processing report to {path.with_name(path.stem + "-report.json")}.')


def revert_one(path, plan=False, verbose=False):
    """Restore the most recent original for this filename; overwrite processed image."""
    if path.suffix.lower() != '.png':
        raise ValueError(f'Only PNG images can be reverted: {path}')
    directory = path.parent / '.originals'
    base = path.stem + '-orig'
    candidates = []
    for item in directory.iterdir() if directory.is_dir() else ():
        if item.suffix.lower() != '.png' or not item.stem.startswith(base):
            continue
        tail = item.stem[len(base):]
        if tail == '':
            generation = 1
        elif tail.startswith('.') and tail[1:].isdigit() and int(tail[1:]) >= 2:
            generation = int(tail[1:])
        else:
            continue
        candidates.append((generation, item))
    if not candidates:
        raise FileNotFoundError(f'No original backup for {path.name} in {directory}; nothing changed')
    _, backup = max(candidates, key=lambda entry: entry[0])
    if plan:
        print(f'REVERT PLAN {path}: restore {backup} -> {path}; overwrite current image; remove restored backup')
        print(f'  {cleanup_command(path, ["--revert"])}')
        return
    if verbose:
        print(f'[{path.name}] Restoring newest backup {backup.name}', flush=True)
    # Validate the backup before changing the destination. Keep it intact until
    # the restored bytes have been staged and verified.
    with Image.open(backup) as source:
        source.verify()
    fd, temp_name = tempfile.mkstemp(prefix='.sheet-revert-', suffix='.png', dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        import shutil
        shutil.copyfile(backup, temp)
        with Image.open(temp) as staged:
            staged.verify()
        os.replace(temp, path)  # Intentionally clobber the cleaned image.
        try:
            backup.unlink()
        except OSError as exc:
            raise OSError(f'Restored {path}, but could not remove backup {backup}: {exc}') from exc
    finally:
        temp.unlink(missing_ok=True)
    print(f'OK {path.name}' + (f' — restored from {backup.name}' if verbose else ''))


def cli(argv=None):
    p=argparse.ArgumentParser(description='Unified sticker sheet cleanup. Default: all steps, with original backed up and replaced.')
    p.add_argument('images',nargs='*',type=Path,help='PNG images or directories of PNGs')
    p.add_argument('--step',choices=(*STAGES,'all'),default='all',help='Run only one stage (default: all)')
    p.add_argument('--background-only',action='store_true',help='Alias for --step background')
    p.add_argument('--strip-only',action='store_true',help='Alias for --step strip')
    p.add_argument('--cleanup', action='store_true', help='Remove pale edge residue from transparent PNGs')
    p.add_argument('--polish', '--polish-only', action='store_true', help='Smooth existing thin white borders only')
    p.add_argument('--measure-border', '--measure-borders', '--measure', '--check-borders', '--check',
                   action='store_true', help='Estimate white border thickness in pixels without writing files')
    p.add_argument('--border-only',action='store_true',help='Alias for --step border')
    p.add_argument('--separate-only',action='store_true',help='Alias for --step separate')
    p.add_argument('--revert',action='store_true',help='Restore newest backup from .originals and overwrite the current image')
    p.add_argument('--plan',action='store_true',help='Show action order and standalone commands. A filename is optional.')
    p.add_argument('--verbose',action='store_true',help='Report each stage while it runs')
    p.add_argument('--border',type=int,default=5,help='New white border in pixels (default 5)')
    p.add_argument('--gap',type=int,default=5,help='Preferred gap in pixels (default 5, minimum 3)')
    p.add_argument('--max-trim',type=int,default=24,help='Maximum old border removal in pixels (default 24)')
    p.add_argument('--grid',help='Known layout CxR for touching stickers (e.g. 4x2)')
    p.add_argument('--anchors', help='Sticker centers as JSON [[x,y],...] with coordinates from 0 to 1. For touching or uneven layouts.')
    p.add_argument('--copy',action='store_true',help='Write -clean.png instead of replacing the input')
    p.add_argument('--debug',action='store_true',help='Write a JSON report alongside output')
    args=p.parse_args(argv)
    if args.measure_border and (args.revert or args.copy or args.debug or args.grid or args.anchors
                                 or args.step != 'all' or any((args.background_only, args.strip_only,
                                     args.border_only, args.separate_only, args.cleanup, args.polish))):
        p.error('--measure-border is a read-only mode. Use it without cleanup, revert or output options.')
    if args.revert:
        if args.copy or args.debug or args.grid or args.anchors or args.step != 'all' or any((args.background_only,args.strip_only,args.border_only,args.separate_only,args.cleanup,args.polish)):
            p.error('--revert cannot be combined with processing-stage, --grid, --copy, or --debug options')
        if not args.images:
            p.error('--revert requires a PNG filename or directory')
        targets = []
        for item in args.images:
            if item.is_dir():
                originals = item / '.originals'
                if not originals.is_dir():
                    p.error(f'No .originals directory in {item}')
                stems = set()
                for candidate in originals.glob('*-orig*.png'):
                    name = candidate.stem
                    import re
                    match = re.fullmatch(r'(.+)-orig(?:\.(?:[2-9]|[1-9][0-9]+))?', name)
                    if match:
                        stems.add(match.group(1))
                targets.extend(item / (stem + '.png') for stem in sorted(stems))
            else:
                targets.append(item)
        failures = 0
        for path in dict.fromkeys(x.resolve() for x in targets):
            try:
                revert_one(path, plan=args.plan, verbose=args.verbose)
            except Exception as exc:
                failures += 1
                print(f'ERROR reverting {path.name}: {type(exc).__name__}: {exc}\n  Current image: not overwritten unless restoration succeeded.\n  Next: check .originals for a valid backup.', file=sys.stderr)
        return 1 if failures else 0
    aliases=[(args.background_only,'background'),(args.strip_only,'strip'),(args.border_only,'border'),(args.separate_only,'separate'),
             (args.cleanup,'cleanup'), (args.polish,'polish')]
    chosen=[name for active,name in aliases if active]
    if len(chosen)>1 or (chosen and args.step!='all'):p.error('Choose a single processing stage')
    step=chosen[0] if chosen else args.step
    if not 3<=args.gap<=100:p.error('--gap must be at least 3 pixels')
    if not 0<=args.border<=24:p.error('--border must be 0..24 pixels')
    if not 0<=args.max_trim<=24:p.error('--max-trim must be 0..24 pixels')
    grid=None
    if args.grid:
        try:
            grid=tuple(int(n) for n in args.grid.lower().split('x'))
            if len(grid)!=2 or min(grid)<1 or grid[0]*grid[1]>64:raise ValueError()
        except ValueError:p.error('--grid must be CxR with 1..64 cells')
    anchors = None
    if args.anchors:
        if grid or step != 'all':
            p.error('--anchors requires full cleanup and cannot be combined with --grid')
        try:
            anchors = json.loads(args.anchors)
            if not isinstance(anchors, list) or not 1 <= len(anchors) <= 64:
                raise ValueError()
            if any(not isinstance(point, list) or len(point) != 2 or
                   any(type(value) not in (int, float) or not 0 <= value <= 1 for value in point)
                   for point in anchors):
                raise ValueError()
            if len({tuple(point) for point in anchors}) != len(anchors):
                raise ValueError()
        except (ValueError, TypeError):
            p.error('--anchors must contain distinct [x,y] coordinates in the range 0..1')
    if args.plan and not args.images:
        print_cleanup_plan(None, None, args, step)
        return 0
    if not args.images:p.error('Provide at least one PNG image or a directory. Example: python3 sheet_cleanup.py sheet.png')
    paths=[]
    for item in args.images:
        if item.is_dir():
            paths += sorted(x for x in item.iterdir() if x.suffix.lower()=='.png' and not x.stem.endswith(('-clean','-preview','-orig')))
        else:paths.append(item)
    paths=list(dict.fromkeys(x.resolve() for x in paths))
    failures=0
    for path in paths:
        backup=path.parent/'.originals'/f'{path.stem}-orig.png'
        output=path.with_name(path.stem+'-clean.png') if args.copy else path
        if args.plan:
            print_cleanup_plan(path, output, args, step)
            continue
        try:
            if not path.is_file():raise FileNotFoundError(f'Input file does not exist: {path}')
            if path.suffix.lower()!='.png':raise ValueError('Only PNG input is supported')
            with path.open('rb') as stream, Image.open(stream) as src:
                input_stat = os.fstat(stream.fileno())
                src.load()
                original = src.copy()
            if args.measure_border:
                from border_polish import estimate_white_rim

                estimate = estimate_white_rim(np.asarray(original.convert('RGBA')))
                if estimate is None:
                    print(f'{path.name} — no measurable white rim against transparency')
                else:
                    low, typical, high, count = estimate
                    spread = f' (most edges {low}–{high} px)' if low != high else ''
                    print(f'{path.name} — about {typical} px{spread}, across {count} rim(s)')
                continue
            def log(msg):
                if args.verbose:print(f'[{path.name}] {msg}',flush=True)
            result,report=execute_pipeline(original,[step],args.border,args.gap,args.max_trim,grid,log,anchors=anchors)
            if step == 'all' and result.width * 4 != result.height * 7:
                raise RuntimeError('Full cleanup must produce a 7:4 canvas')
            if step != 'all' and result.size != original.size:
                raise RuntimeError('Individual cleanup stage changed canvas dimensions')
            if report.get('unchanged') and not args.copy:
                if args.debug:
                    report.update(input=str(path), output=str(path), backup=None)
                    (path.parent/(path.stem+'-report.json')).write_text(json.dumps(report,indent=2,default=str)+'\n')
                for stage in report['stages']:
                    review = stage.get('details', {}).get('review_note')
                    if review:
                        print(f'NOTE {path.name}: {review}', file=sys.stderr)
                print(f'OK {path.name} — unchanged')
                continue
            fd,tmp=tempfile.mkstemp(prefix='.sheet-cleanup-',suffix='.png',dir=path.parent)
            os.close(fd)
            try:
                png_info = PngInfo()
                for field in ('stixcut-cleanup', 'stixcut-review'):
                    if field in result.info:
                        png_info.add_text(field, result.info[field])
                result.save(tmp,format='PNG',pnginfo=png_info)
                with Image.open(tmp) as check:
                    check.load()
                    if not np.array_equal(np.asarray(check),np.asarray(result)):raise RuntimeError('Staged PNG failed pixel verification')
                if args.copy:
                    try:
                        os.link(tmp, output)
                    except FileExistsError:
                        raise FileExistsError(f'Copy output exists: {output}; remove or rename it before retrying') from None
                else:
                    current_stat = path.stat()
                    if (not os.path.samestat(input_stat, current_stat) or
                            (input_stat.st_size, input_stat.st_mtime_ns) !=
                            (current_stat.st_size, current_stat.st_mtime_ns)):
                        raise OSError('Input changed during processing. Retry with the current image.')
                    backup.parent.mkdir(exist_ok=True)
                    n=2
                    while True:
                        try:
                            os.link(path, backup)
                            break
                        except FileExistsError:
                            backup = backup.parent / f'{path.stem}-orig.{n}.png'
                            n += 1
                    try:
                        os.replace(tmp, path)
                    except Exception:
                        backup.unlink()
                        raise
                if args.debug:
                    report.update(input=str(path),output=str(output),backup=str(backup) if not args.copy else None)
                    (path.parent/(path.stem+'-report.json')).write_text(json.dumps(report,indent=2,default=str)+'\n')
            finally:Path(tmp).unlink(missing_ok=True)
            for stage in report['stages']:
                details = stage.get('details', {})
                review = details.get('review_note')
                if review is None and args.verbose:
                    review = cleanup_review(details, minimum_pixels=1)
                if review:
                    print(f'NOTE {path.name}: {review}', file=sys.stderr)
            success = f'OK {path.name}'
            if args.verbose:
                success += f' — {step}, output {output.name}'
                if not args.copy:
                    success += f', backup {backup.name}'
            print(success)
        except Exception as e:
            failures+=1
            print(f'ERROR {path.name}: {type(e).__name__}: {e}\n  Stage: {step}\n  Original: not intentionally modified if processing failed.\n  Next: inspect the named condition; for touching stickers try --grid CxR; use --plan to inspect the intended actions.',file=sys.stderr)
    return 1 if failures else 0

if __name__=='__main__':sys.exit(cli())
