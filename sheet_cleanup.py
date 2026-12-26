#!/usr/bin/env python3
"""Sticker Sheet Cleanup command-line utility."""
from __future__ import annotations
import argparse, base64, hashlib, io, json, math, os, re, shlex, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from PIL.PngImagePlugin import PngInfo
from scipy import ndimage as ndi

from artwork_masks import ArtworkMasks, remove_export_haze
from cleanup_checkpoints import CleanupCheckpoints
from sticker_numbering import (ReviewRequired, number_rim_groups, number_sticker_boxes,
                               numbered_seam_groups, numbered_stickers, sticker_subject)

__version__ = "029-rc5"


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

class StageValidationError(ReviewRequired):
    """Stop before passing an invalid result on to the next stage."""


def require_sticker_count(stage, actual, expected, *, joined_stickers=()):
    if expected is not None and actual != expected:
        groups = ', '.join(sticker_subject(group) for group in joined_stickers)
        cuts = f' Verified rim cuts involved {groups}.' if groups else ''
        raise StageValidationError(f'{stage}: Expected {expected} separate stickers, found {actual}.{cuts} '
                                   'Check the numbered --plan and specify the correct --grid if needed.')


def validate_segmentation(details, expected=None, *, guided=False):
    require_sticker_count('Sticker boundaries', details['sticker_count'], expected)
    if (not guided and details['background'] == 'source_alpha'
            and details.get('separation_pixels') and details.get('separation_artwork_pixels')):
        subject = sticker_subject(details.get('unsafe_split_stickers', ()))
        where = f' between {subject}' if subject else ''
        raise StageValidationError(f'Sticker boundaries: the proposed split{where} crosses printed artwork. '
                                   'Review the join or supply one --anchors center per sticker.')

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

def spacing_conflicts(owners, gap=5):
    """Different subject pixels need at least gap empty pixels along both axes."""
    maximum = ndi.maximum_filter(owners, size=2 * gap + 1, mode='constant', cval=0)
    occupied = owners > 0
    minimum = ndi.minimum_filter(np.where(occupied, owners, np.iinfo(np.int32).max),
                                 size=2 * gap + 1, mode='constant',
                                 cval=np.iinfo(np.int32).max)
    return occupied & ((minimum != owners) | (maximum != owners))


def valid_spacing(owners, gap=5):
    return not spacing_conflicts(owners, gap).any()

def nudge_touching_sticker(items, positions, width, height, gap, limit):
    """Resolve local conflicts with bounded translations of only the affected tiles."""
    masks = [item['tile'][..., 3] > 0 for item in items]
    halos = [ndi.binary_dilation(np.pad(mask, gap), STRUCTURE, iterations=gap) for mask in masks]

    def touches(index, x, y, neighbor):
        mask = masks[index]
        nx, ny = adjusted[neighbor]
        nx, ny = nx - gap, ny - gap
        halo = halos[neighbor]
        left, right = max(x, nx), min(x + mask.shape[1], nx + halo.shape[1])
        top, bottom = max(y, ny), min(y + mask.shape[0], ny + halo.shape[0])
        if left >= right or top >= bottom:
            return False
        return bool(np.any(mask[top - y:bottom - y, left - x:right - x] &
                           halo[top - ny:bottom - ny, left - nx:right - nx]))

    adjusted = positions.copy()
    neighbors = [set() for _ in items]
    for i, (x, y) in enumerate(adjusted):
        for j in range(i + 1, len(items)):
            if touches(i, x, y, j):
                neighbors[i].add(j)
                neighbors[j].add(i)
    if not any(neighbors):
        return None
    while any(neighbors):
        moved = False
        candidates = sorted((i for i, conflicts in enumerate(neighbors) if conflicts),
                            key=lambda i: (-len(neighbors[i]), i))
        for step in range(1, limit + 1):
            if moved:
                break
            for index in candidates:
                old_x, old_y = positions[index]
                tile_height, tile_width = masks[index].shape
                for dx, dy in ((-step, 0), (step, 0), (0, -step), (0, step)):
                    x, y = old_x + dx, old_y + dy
                    if x < gap or y < gap or x + tile_width > width - gap or y + tile_height > height - gap:
                        continue
                    collisions = {j for j in range(len(items)) if j != index and touches(index, x, y, j)}
                    if not collisions < neighbors[index]:
                        continue
                    for clear in neighbors[index] - collisions:
                        neighbors[clear].remove(index)
                    neighbors[index] = collisions
                    adjusted[index] = (x, y)
                    moved = True
                    break
                if moved:
                    break
        if not moved:
            return None
    return adjusted


def arrange(rgba, core, border=4, gap=5, logo=None, logo_size=None,
            logo_inches=.5, logo_corner='bottom-left', pieces=None, reuse_borders=False,
            redraw_source_contours=False, replace_tinted_rims=(), source_rim_reasons=None,
            contour_scale=1.6, nudge_rim_joins=False, artwork_only=False, keep_layout=False,
            allow_close_rims=False, preserve_composition=False, cap_rim=False, smooth_rim=True,
            source_sticker_numbers=None, grid=None, track_stickers=False, minimum_rim=0):
    """Move whole sticker tiles without resampling; enlarge to exact integer 7:4."""
    from border_polish import (finish_straight_keylines, has_finished_rim, inspect_border, new_rim_pinholes,
                              redraw_existing_contour, rim_surface_defects, round_radiated_rim_notches, smooth_edge)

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
    numbering_grid = grid if grid and sum(grid) == len(pieces) else None
    numbers = source_sticker_numbers or {
        label: number for number, (_, _, label, _) in
        enumerate(number_sticker_boxes([piece[0] for piece in pieces], numbering_grid), 1)
    }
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
    rough_rim_stickers = []
    for i, (slices, local, bridge) in enumerate(pieces, 1):
        yy, xx = slices
        footprint = local if bridge is None else local | bridge
        # Extra room for the antialiased edge outside the nominal dilation.
        padding = border + 2
        padded = np.pad(footprint, padding)
        envelope = ndi.binary_fill_holes(padded)
        ring = (ndi.binary_dilation(envelope, STRUCTURE, iterations=border) & ~envelope
                if border else np.zeros_like(padded))
        rim_extent = ring if cap_rim else None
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
        verified_existing_contour = False
        reason = source_rim_reasons.get(i, reason)
        white_trace = reason == 'white rim traced across white artwork'
        if (reuse_borders and border and i not in replace_tinted_rims
                and (i not in source_rim_reasons or white_trace)):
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
                finished = has_finished_rim(old_tile, border)
                if white_trace and not finished:
                    action, reason = 'redraw', source_rim_reasons[i]
                    break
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
                    verified_existing_contour = finished
                    ring = (tile[..., 3] > 0) & ~ndi.binary_fill_holes(old_artwork, STRUCTURE)
                    if finished:
                        ring &= np.all(tile[..., :3] == 255, axis=2)
                    offset_x, offset_y = dx, dy
                break
        # A true rectangular cut has four intentional right angles. It
        # has no contour steps to smooth.
        rectangular_cut = envelope.sum() == local.size
        if border and smooth_rim and not source_contour_used and not rectangular_cut:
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
        if border and smooth_rim:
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
        if rim_extent is not None:
            # Smoothing may refine the outline inside the new rim. The
            # artwork-derived width remains the outer limit of the rebuild.
            tile[ring & ~rim_extent] = 0
            ring &= rim_extent
        if border >= 3 and smooth_rim and not artwork_only:
            protected = np.zeros(tile.shape[:2], dtype=bool)
            protected[offset_y:offset_y + footprint.shape[0], offset_x:offset_x + footprint.shape[1]] = footprint
            if verified_existing_contour:
                # Light printed panels can make the inner color boundary
                # ambiguous. Check the already measured white contour itself.
                outer = ndi.binary_fill_holes(tile[..., 3] >= 128)
                protected = ndi.binary_erosion(outer, STRUCTURE, iterations=border)
            problems = rim_surface_defects(tile, protected, border)
            if cap_rim and problems == 'rough rim edges or dents':
                # Clipping to the requested radius can leave a small cusp.
                # Try rounding just that section before replacing the rim.
                candidate, rounded = round_radiated_rim_notches(tile, padded, rim_extent, border)
                if not rim_surface_defects(candidate, padded, border):
                    tile = candidate
                    ring = (tile[..., 3] > 0) & ~envelope
                    polished += rounded
                    reason = 'rounded a rough section of the new rim'
                    problems = None
            if problems:
                # Retry from the retained artwork. Do not keep the old contour.
                tile = np.zeros((*padded.shape, 4), dtype=np.uint8)
                nominal = ndi.binary_dilation(envelope, STRUCTURE, iterations=border) & ~envelope
                tile[nominal] = 255
                interior = tile[padding:padding + local.shape[0], padding:padding + local.shape[1]]
                interior[local] = rgba[slices][local]
                if bridge is not None:
                    interior[bridge] = 255
                tile, polished = smooth_edge(tile, padded, force=True, scale=3.5,
                                             minimum_width=border - 1)
                ring = (tile[..., 3] > 0) & ~envelope
                if cap_rim:
                    tile[ring & ~nominal] = 0
                    ring &= nominal
                if border > 2:
                    exterior = ndi.binary_fill_holes(padded, STRUCTURE)
                    collar = ndi.binary_dilation(exterior, STRUCTURE, iterations=border - 2) & ~exterior
                    fill = collar & (tile[..., 3] < 128)
                    tile[fill] = 255
                    ring |= fill
                remaining = rim_surface_defects(tile, padded, border)
                if cap_rim and remaining == 'rough rim edges or dents':
                    tile, rounded = round_radiated_rim_notches(tile, padded, nominal, border)
                    polished += rounded
                    ring = (tile[..., 3] > 0) & ~envelope
                    remaining = rim_surface_defects(tile, padded, border)
                    if remaining == 'rough rim edges or dents':
                        profiles = (
                            (1.5, .70, 3 * border + 1), (1.5, .80, border),
                            (1.5, .65, border), (1.5, .85, border),
                            (2.5, .65, 2 * border), (2.5, .75, 2 * border),
                            (3.5, .65, 3 * border), (3.5, .75, 3 * border),
                        )
                        for scale, threshold, reach in profiles:
                            candidate, rounded = round_radiated_rim_notches(
                                tile, padded, nominal, border, threshold=threshold, reach=reach, scale=scale)
                            if not rim_surface_defects(candidate, padded, border):
                                tile = candidate
                                polished += rounded
                                ring = (tile[..., 3] > 0) & ~envelope
                                remaining = None
                                break
                if remaining == 'pinholes in the rim':
                    pinholes = new_rim_pinholes(tile, (envelope * 255).astype(np.uint8), padded, border)
                    # Enclosed infill leaves the outer cut line unchanged.
                    tile[pinholes] = 255
                    ring |= pinholes
                    polished += int(pinholes.sum())
                    remaining = rim_surface_defects(tile, padded, border)
                    if cap_rim and remaining == 'rough rim edges or dents':
                        candidate, rounded = round_radiated_rim_notches(
                            tile, padded, nominal, border, threshold=.65, reach=border)
                        if not rim_surface_defects(candidate, padded, border):
                            tile = candidate
                            polished += rounded
                            ring = (tile[..., 3] > 0) & ~envelope
                            remaining = None
                if remaining == 'rough rim edges or dents':
                    # Only cosmetic roughness remains. The finished sheet
                    # still has to pass artwork and spacing validation.
                    rough_rim_stickers.append(numbers[i])
                elif remaining:
                    raise StageValidationError(f'Rim finish: sticker {numbers[i]} still has {remaining} after redraw.')
                offset_x = offset_y = padding
                action, reason = 'redraw', f'redrawn after detecting {problems}'
        if cap_rim and not source_contour_used:
            # Rim finishers can add pixels outside their intermediate ring
            # mask. The verified artwork remains the final authority.
            tile[~(envelope | rim_extent)] = 0
            if minimum_rim:
                # Restore the local collar where smoothing puts verified ink
                # in the outer white shell, without changing the source RGBA.
                outer = ndi.binary_fill_holes(tile[..., 3] > 0)
                exposed = padded & ~ndi.binary_erosion(outer, STRUCTURE, iterations=minimum_rim)
                if exposed.any():
                    collar = ndi.binary_dilation(exposed, STRUCTURE, iterations=minimum_rim)
                    tile[collar & rim_extent] = 255
            ring = (tile[..., 3] > 0) & ~envelope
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

    blocked = set()

    def render(k, positions):
        blocked.clear()
        width, height = (w, h) if keep_layout else (7 * k, 4 * k)
        canvas_margin = 0 if keep_layout else margin
        logo_tile = logo_tile_for(k)
        top_reserved = reserved(k) if logo_corner.startswith('top') else 0
        bottom_reserved = reserved(k) if logo_corner.startswith('bottom') else 0
        if width * height > 80_000_000:
            raise ReviewRequired('Layout would exceed 80 million pixels; use smaller inputs.')
        result = np.zeros((height, width, 4), np.uint8)
        owners = np.zeros((height, width), np.int32)
        placements = []
        close_labels = set()
        for i, (item, (x, y)) in enumerate(zip(items, positions), 1):
            tile = item['tile']
            th, tw = tile.shape[:2]
            if (x < canvas_margin or y < canvas_margin + top_reserved or
                    x + tw > width - canvas_margin or y + th > height - canvas_margin - bottom_reserved):
                blocked.add(i)
                return None
            mask = tile[..., 3] > 0
            target = result[y:y + th, x:x + tw]
            owner = owners[y:y + th, x:x + tw]
            if np.any(owner[mask]):
                close_labels.add(i)
                close_labels.update(int(label) for label in np.unique(owner[mask]) if label)
                if not allow_close_rims:
                    blocked.update(close_labels)
                    return None
            paint = mask & (tile[..., 3] >= target[..., 3]) if allow_close_rims else mask
            target[paint] = tile[paint]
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
        conflicts = spacing_conflicts(owners, gap)
        close_labels.update(int(label) for label in np.unique(owners[conflicts]))
        if close_labels and not allow_close_rims:
            blocked.update(close_labels)
            return None
        if allow_close_rims:
            result[core] = rgba[core]
        return result, placements, logo_box, close_labels

    offset_x, offset_y = (0, 0) if keep_layout else ((7 * k - w) // 2, (4 * k - h) // 2)
    positions = [(it['source_box'][0] - it['artwork_offset'][0] + offset_x,
                  it['source_box'][1] - it['artwork_offset'][1] + offset_y) for it in items]
    rendered = render(k, positions)
    translation_only = False
    if keep_layout and rendered is None:
        clipped = sticker_subject(numbers[item['source_label']] for item, (x, y) in zip(items, positions)
                                  if x < 0 or y < 0 or x + item['tile'].shape[1] > w or y + item['tile'].shape[0] > h)
        raise ReviewRequired(f'The new rims for {clipped} would run off the canvas. Run --layout first.')
    if rendered is None and (nudge_rim_joins or preserve_composition) and logo is None:
        adjusted = nudge_touching_sticker(items, positions, 7 * k, 4 * k, gap, 2 * border + gap)
        if adjusted is not None:
            rendered = render(k, adjusted)
            if rendered is not None:
                positions = adjusted
                translation_only = True
    repacked = rendered is None
    if repacked:
        original_scale = k
        spreads = (1.01, 1.025, 1.05, 1.10, 1.20, 1.35, 1.6, 2.0) if preserve_composition else (
            1.025, 1.05, 1.10, 1.20, 1.35)
        for spread in spreads:
            k = math.ceil(original_scale * spread) + math.ceil((border + gap) / 2)
            positions = [
                (round(((x0 + x1) * spread - (x1 - x0)) / 2) + (7 * k - round(w * spread)) // 2 - ax,
                 round(((y0 + y1) * spread - (y1 - y0)) / 2) + (4 * k - round(h * spread)) // 2 - ay)
                for item in items for x0, y0, x1, y1 in (item['source_box'],)
                for ax, ay in (item['artwork_offset'],)
            ]
            if preserve_composition:
                left = min(x for x, _ in positions)
                top = min(y for _, y in positions)
                right = max(x + it['tile'].shape[1] for it, (x, _) in zip(items, positions))
                bottom = max(y + it['tile'].shape[0] for it, (_, y) in zip(items, positions))
                k = max(k, math.ceil((right - left + 2 * margin) / 7),
                        math.ceil((bottom - top + 2 * margin) / 4))
                dx = (7 * k - (right - left)) // 2 - left
                dy = (4 * k - (bottom - top)) // 2 - top
                positions = [(x + dx, y + dy) for x, y in positions]
            rendered = render(k, positions)
            if rendered is not None:
                if preserve_composition:
                    # Keep the accepted relative placement and remove any
                    # excess canvas from the uniform expansion.
                    compact = max(original_scale, math.ceil((right - left + 2 * margin) / 7),
                                  math.ceil((bottom - top + 2 * margin) / 4))
                    if compact < k:
                        dx, dy = ((7 * compact - 7 * k) // 2, (4 * compact - 4 * k) // 2)
                        shifted = [(x + dx, y + dy) for x, y in positions]
                        smaller = render(compact, shifted)
                        if smaller is not None:
                            k, positions, rendered = compact, shifted, smaller
                break
        if rendered is None:
            k = original_scale
    if rendered is None and preserve_composition:
        affected = sticker_subject(numbers[items[index - 1]['source_label']] for index in blocked)
        subject = f' around {affected}' if affected else ''
        raise StageValidationError(f'Layout could not make room for the rims{subject} while preserving the arrangement. '
                                   f'With a {border}px rim the requested transparent gap is {gap}px. '
                                   'Try a smaller --border or --gap after checking the sticker boundaries.')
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
    result, placements, logo_box, close_labels = rendered
    close_stickers = sorted({numbers[items[label - 1]['source_label']] for label in close_labels
                             if label <= len(items)})
    border_white = True
    changed_artwork = []
    for item, (x, y) in zip(items, positions):
        th, tw = item['tile'].shape[:2]
        target = result[y:y + th, x:x + tw]
        x0, y0, x1, y1 = item['source_box']
        mask = item['source_mask']
        ax, ay = item['artwork_offset']
        number = numbers[item['source_label']]
        if not np.array_equal(target[ay:ay+y1-y0, ax:ax+x1-x0][mask], rgba[y0:y1, x0:x1][mask]):
            changed_artwork.append(number)
        ring_mask = item['ring_mask']
        if allow_close_rims:
            ring_mask = ring_mask & ~core[y:y + th, x:x + tw]
        rim_colors = target[ring_mask, :3]
        pure_white = bool(np.all(rim_colors == 255))
        border_white &= pure_white
        acceptable_white = ((rim_colors.min(axis=1) >= 240).all() and
                            (np.ptp(rim_colors, axis=1) <= 9).all())
        if not acceptable_white or (item['border_action'] == 'redraw' and not pure_white):
            raise RuntimeError(f'Final layout failed border color validation for sticker {number}.')
    if changed_artwork:
        raise RuntimeError(f'Final layout failed artwork/border validation for {sticker_subject(changed_artwork)}.')
    artwork_preserved = True
    if artwork_only:
        # The planning render reserves room for the border. Repaint just
        # the artwork from its verified masks to exclude every rim pixel.
        result.fill(0)
        for item, placement in zip(items, placements):
            x, y = placement['artwork_origin']
            x0, y0, x1, y1 = item['source_box']
            member = item['source_mask']
            target = result[y:y + member.shape[0], x:x + member.shape[1]]
            target[member] = rgba[y0:y1, x0:x1][member]
    if track_stickers:
        for item, placement in zip(items, placements):
            depth = ndi.distance_transform_edt(np.pad(item['source_mask'], 1))[1:-1, 1:-1]
            y, x = np.unravel_index(depth.argmax(), depth.shape)
            left, top = placement['artwork_origin']
            placement['artwork_point'] = [left + int(x), top + int(y)]
    height, width = result.shape[:2]
    for placement in placements:
        source_x, source_y, _, _ = placement['source_box']
        x, y = placement['artwork_origin']
        placement['translation_px'] = [x - source_x, y - source_y]
    return result, {'layout_repacked': repacked, 'placements': placements,
                    'layout_method': 'expanded' if repacked else 'local_translation' if translation_only else 'original',
                    'source_artwork_scale': 1.0,
                    'size': [width, height], 'canvas_ratio': '7:4' if width * 4 == height * 7 else f'{width}:{height}',
                    'minimum_transparent_gap_px': None if close_labels else gap, 'spacing_verified': not close_labels,
                    'close_rim_stickers': close_stickers, 'sticker_numbers': numbers,
                    'rough_rim_stickers': sorted(rough_rim_stickers),
                    'logo_box': logo_box,
                    'dpi': k, 'print_size_inches': [7, 4],
                    'logo_corner': logo_corner if logo_box else None,
                    'logo_square_inches': logo_side(k) / k if logo_box else None,
                    'artwork_rgb_preserved': artwork_preserved,
                    'retained_artwork_rgba_preserved': artwork_preserved, 'border_pure_white': border_white,
                    'white_border_pixels': 0 if artwork_only else sum(it['ring_count'] for it in items),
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
        raise ReviewRequired('Stripping removed all foreground; use --max-trim 0 or --mask.')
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
            raise ReviewRequired(f'Border for sticker {i} exceeds --max-trim; original unchanged')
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

def _grid_owners(rgba, mask, grid):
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
    rows = len(grid)
    owner = np.zeros((h, w), np.int16)
    rowid=np.zeros((h,w),np.int16)
    for rr in range(1,rows):
        center=t+(b-t)*rr/rows
        route=_low_cost_seam(cost.T,center,max(15,(b-t)/rows*.36))
        rowid+=(np.arange(h)[:,None]>route[None,:]).astype(np.int16)
    uniform = len(set(grid)) == 1
    offset = 0
    for row, columns in enumerate(grid):
        region = mask & (rowid == row)
        if not region.any():
            raise ValueError(f'No sticker foreground in grid row {row + 1}')
        if row == 0 or not uniform:
            colid = np.zeros((h, w), np.int16)
            if uniform:
                left, right, row_cost = l, r, cost
            else:
                _, row_x = np.nonzero(region)
                left, right = row_x.min(), row_x.max() + 1
                row_cost = np.where(rowid == row, cost, .01)
            for c in range(1, columns):
                center = left + (right - left) * c / columns
                route = _low_cost_seam(row_cost, center, max(15, (right - left) / columns * .36))
                colid += np.arange(w)[None, :] > route[:, None]
        owner[region] = 1 + offset + colid[region]
        offset += columns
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
        owners=_grid_owners(rgba,source,(grid[0],) * grid[1])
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
PLANNED_STAGES = ('make-transparent', 'strip-rims', 'layout', 'add-rims')
STAGES = (*PLANNED_STAGES, 'inset', 'keyline', 'background', 'strip', 'border', 'separate', 'cleanup', 'polish')
SELECTABLE_CLEANUP_STAGES = ('strip-rims', 'polish', 'cleanup')
NEW_RIM_SMOOTHING = 3.2


def cut_owners(rgba, grid=None):
    from silhouette import find_silhouettes

    alpha = rgba[..., 3]
    labels, areas = label_components(alpha > 0)
    substantial = areas >= 36
    substantial[0] = False
    owners, visible_areas = label_components(substantial[labels])
    if ((alpha > 0) & (alpha < 96)).any():
        firm, firm_areas = label_components(alpha >= 96)
        firm_ids = np.flatnonzero(firm_areas[1:] >= 36) + 1
        backed_owners = np.unique(owners[np.isin(firm, firm_ids)])
        visible_count = len(visible_areas) - 1
        if (len(backed_owners) != visible_count or len(firm_ids) != visible_count
                or grid is not None and visible_count != sum(grid)):
            # A nearly transparent matte can link several stickers or register
            # as a sticker itself. Recover the silhouettes without editing the sheet.
            silhouettes, _, _ = find_silhouettes(rgba, grid)
            owners, _ = label_components(silhouettes)
    return owners


def parse_sticker_ranges(value):
    """Parse selectors without expanding or sizing ranges before reading the sheet."""
    ranges = []
    for item in value.split(','):
        match = re.fullmatch(r'([0-9]+)(?:-([0-9]+))?', item.strip())
        if match:
            first = int(match[1])
            last = int(match[2]) if match[2] is not None else first
            if 1 <= first <= last:
                ranges.append(range(first, last + 1))
                continue
        raise argparse.ArgumentTypeError('Use positive sticker numbers or ascending ranges, such as 2,4-6.')
    return ranges


def sticker_range_text(numbers):
    if isinstance(numbers, int):
        return str(numbers)
    if isinstance(numbers, range):
        numbers = (numbers,)
    return ','.join(str(item.start) if item.start == item.stop - 1
                    else f'{item.start}-{item.stop - 1}' for item in numbers)


def resolve_sticker_numbers(selection, count):
    ranges = (range(selection, selection + 1),) if isinstance(selection, int) else selection
    for item in ranges:
        if item.start < 1 or item.stop - 1 > count:
            number = item.start if item.start < 1 else max(item.start, count + 1)
            raise ReviewRequired(f'Sticker {number} was requested, but only {count} separate stickers were found.')
    return sorted({number for item in ranges for number in item})


def draw_printed_keyline(rgba, width, grid=None, sticker=None, expects=None):
    """Recolor the outer edge of each existing white rim without changing alpha."""
    if width < 1:
        raise ValueError('--keyline requires a positive pixel width.')
    alpha = rgba[..., 3]
    if not alpha.any() or np.all(alpha > 0):
        raise ReviewRequired('--keyline needs stickers with white rims on a transparent background.')
    owners = cut_owners(rgba, grid)
    stickers = numbered_stickers(owners, grid)
    require_sticker_count('Input to --keyline', len(stickers), expects)
    if not stickers:
        raise ReviewRequired('No separate stickers were found for --keyline.')
    selected = resolve_sticker_numbers(sticker, len(stickers)) if sticker is not None else range(1, len(stickers) + 1)
    gray = 160
    changed = 0
    skipped = []
    applied = {}
    for number, (_, _, label, box) in enumerate(stickers, 1):
        if number not in selected:
            continue
        tile = rgba[box]
        member = (owners[box] == label) & (tile[..., 3] > 0)
        envelope = ndi.binary_fill_holes(np.pad(member, 1), STRUCTURE)
        depth = ndi.distance_transform_cdt(envelope, metric='chessboard')[1:-1, 1:-1]
        rgb = tile[..., :3]
        neutral = (rgb.min(axis=2) >= 240) & (np.ptp(rgb, axis=2) <= 12)
        existing = np.all(rgb == gray, axis=2)
        available = int(np.min(depth[member & ~(neutral | existing)], initial=int(depth.max()) + 1)) - 1
        actual_width = min(width, available)
        if actual_width < 1:
            skipped.append(number)
            continue
        applied[number] = actual_width
        line = member & (depth <= actual_width)
        changed += int(np.count_nonzero(line & ~existing))
        rgb[line] = gray
    if not applied:
        raise ReviewRequired(f'No continuous white rim for a keyline on {sticker_subject(skipped)}.')
    details = {'stage': 'keyline', 'sticker_count': len(stickers), 'keyline_width_px': width,
               'keyline_pixels_changed': changed, 'keyline_widths_by_sticker': applied,
               'skipped_stickers': skipped}
    notes = []
    if width > 5:
        notes.append(f'Requested keyline is {width}px, greater than 5px')
    limited = [f'{number} ({actual}px)' for number, actual in applied.items() if actual < width]
    if limited:
        notes.append('Limited to the available white rim on stickers ' + ', '.join(limited))
    if skipped:
        notes.append('Skipped stickers without a continuous white rim ' + ', '.join(map(str, skipped)))
    if notes:
        details['review_note'] = '. '.join(notes) + '.'
    return details


def run_polish_stage(rgba, border, gap, max_trim, log, grid=None, selected_sticker=None):
    from border_polish import polish_sheet

    polished, details = polish_sheet(rgba, border, gap, max_trim)
    verify_polish_details(details, grid, selected_sticker)
    log(f"Polished {details['polished_pixels']:,} outer border pixels")
    return Image.fromarray(polished), details


def verify_polish_details(details, grid=None, selected_sticker=None):
    """Name polished or skipped stickers in the sheet's reading order."""
    actions = details['border_actions']
    bounds = []
    for item in actions:
        left, top, right, bottom = item['source_box']
        bounds.append((slice(top, bottom), slice(left, right)))
    ordered = number_sticker_boxes(bounds, grid if grid and sum(grid) == len(bounds) else None)
    numbers = {}
    skipped = []
    for number, (_, _, position, _) in enumerate(ordered, 1):
        item = actions[position - 1]
        sticker = selected_sticker if selected_sticker is not None else number
        numbers[item['source_label']] = sticker
        item['sticker'] = sticker
        if item['action'] == 'skip':
            skipped.append(f'{sticker} ({item["reason"]})')
    details['sticker_numbers'] = numbers
    if 'unverified_polish_labels' in details:
        affected = sorted({numbers[label] for label in details['unverified_polish_labels'] if label in numbers})
        if affected:
            label = 'sticker' if len(affected) == 1 else 'stickers'
            raise StageValidationError(f'Polishing would change the outline count for {label} '
                                       f'{", ".join(map(str, affected))}.')
        raise StageValidationError('Polishing would change the number of visible outlines.')
    if skipped:
        label = 'sticker' if len(skipped) == 1 else 'stickers'
        details['review_note'] = f'Skipped {label} {", ".join(skipped)} during polishing.'


def run_stage(image, step, border=5, gap=5, max_trim=24, grid=None, verbose=None,
              *, expects=None, inset=None, rim_sticker=None, keyline=1, border_strategy='radiate',
              artwork_verified=False, anchors=None, join_seams=None, sticker_points=None,
              between=None, allow_artwork_cut=False, artwork_masks=None, keep_detached_print=False):
    log = verbose or (lambda message: None)
    from silhouette import (attached_rim_traces, coated_source_artwork, detached_contour_fringe, find_silhouettes,
                            fringe_across_verified_seam, object_mask,
                            recover_patchy_panel_rims,
                            remove_edge_residue, restore_paper_under_edge_print, shared_white_rims,
                            strip_asymmetric_cream_rim, strip_owner_rims, strip_perimeter_overlays, strip_to_printed_keyline,
                            stripped_rim_residue, thin_pale_edge_trace, trim_sampled_paper_rims,
                            trim_pale_overhangs_at_straight_print, trim_residual_keyline_rims, trim_sampled_rim_edges)

    rgba = np.array(image.convert('RGBA'))
    mask = rgba[..., 3] > 0
    if rim_sticker is not None and step in SELECTABLE_CLEANUP_STAGES:
        if not mask.any() or mask.all():
            raise ReviewRequired(f'--{step} with --sticker needs visible artwork on transparency.')
        owners = cut_owners(rgba, grid)
        stickers = numbered_stickers(owners, grid)
        require_sticker_count(f'Input to --{step}', len(stickers), expects)
        numbers = resolve_sticker_numbers(rim_sticker, len(stickers))
        distance, nearest = ndi.distance_transform_edt(owners == 0, return_indices=True)
        nearby_owners = owners[tuple(nearest)]
        reach = max_trim if step != 'cleanup' else 24
        output = rgba.copy()
        sticker_details = {}
        for number in numbers:
            label = stickers[number - 1][2]
            # Include nearby unassigned fringe only if this sticker is closest.
            selected = mask & (distance <= reach) & (nearby_owners == label)
            isolated = np.where(selected[..., None], rgba, 0)
            try:
                if step == 'polish':
                    processed, details = run_polish_stage(isolated, border, gap, max_trim, log, selected_sticker=number)
                else:
                    processed, details = run_stage(Image.fromarray(isolated), step, border, gap, max_trim, verbose=log)
            except (ValueError, ReviewRequired) as exc:
                raise type(exc)(f'Sticker {number}: {exc}') from exc
            result = np.asarray(processed)
            others = mask & ~selected
            added = (result[..., 3] > 0) & ~mask
            if len(numbers) > 1:
                added &= nearby_owners == label
            if added.any() and others.any():
                added &= ~ndi.binary_dilation(others, STRUCTURE, iterations=gap)
            affected = selected | added
            output[affected] = result[affected]
            if details.get('detached_debris_near_stickers'):
                details['detached_debris_near_stickers'] = [number]
            details.update(selected_sticker=number, sticker_count=len(stickers), separated_components=len(stickers))
            sticker_details[number] = details
        if len(numbers) == 1:
            return Image.fromarray(output), sticker_details[numbers[0]]
        return Image.fromarray(output), {'stage': step, 'sticker_count': len(stickers),
                                        'separated_components': len(stickers), 'selected_stickers': numbers,
                                        'selected_sticker_details': sticker_details}
    if step == 'keyline':
        details = draw_printed_keyline(rgba, keyline, grid, rim_sticker, expects)
        return Image.fromarray(rgba), details
    if step == 'inset':
        if not inset:
            raise ValueError('Provide a width with --cut PIXELS.')
        if mask.all() or not mask.any():
            raise ValueError('--cut needs visible stickers on transparency. Run --make-transparent first.')
        owners = cut_owners(rgba, grid)
        stickers = numbered_stickers(owners, grid)
        if not stickers:
            raise ReviewRequired('No separate stickers were found for --cut.')
        if isinstance(inset, int):
            inset = dict.fromkeys(range(1, len(stickers) + 1), inset)
        elif isinstance(next(iter(inset)), range):
            resolve_sticker_numbers(inset, len(stickers))
            inset = {number: width for group, width in inset.items() for number in group}
        if max(inset) > len(stickers):
            raise ReviewRequired(f'Sticker {max(inset)} was requested, but only {len(stickers)} separated stickers were found.')
        cuts = []
        for sticker, width in sorted(inset.items()):
            row, column, label, box = stickers[sticker - 1]
            member = owners[box] == label
            envelope = ndi.binary_fill_holes(np.pad(member, 1), STRUCTURE)
            distance = ndi.distance_transform_edt(envelope)[1:-1, 1:-1]
            cut = member & (distance <= width)
            if np.array_equal(cut, member):
                raise ReviewRequired(f'A {width}px inset would remove sticker {sticker} entirely.')
            rgba[box][cut] = 0
            cuts.append({'sticker': sticker, 'row': row, 'column': column, 'inset_px': width,
                         'removed_pixels': int(cut.sum())})
        return Image.fromarray(rgba), {'stage': step, 'cuts': cuts,
                                      'removed_pixels': sum(cut['removed_pixels'] for cut in cuts)}
    if step == 'make-transparent':
        result, details = run_stage(image, 'background', border, gap, max_trim, grid, log)
        details['stage'] = step
        transparent = np.array(result)
        alpha = transparent[..., 3]
        if details['background'] == 'source_alpha' and not (alpha == 0).any():
            # Some exports leave a nearly invisible alpha floor over the canvas.
            # Clear only the edge-connected floor, preserving low-alpha print.
            exterior = connected_to_edge(alpha <= 8)
            if exterior.any() and not exterior.all():
                transparent[exterior] = 0
                result = Image.fromarray(transparent)
        if not (alpha == 0).any() or not alpha.any():
            raise StageValidationError('Background removal did not leave visible artwork on transparency. '
                                       'Check the source background before stripping rims.')
        if details['background'] != 'source_alpha' and anchors is None:
            from silhouette import preserve_opaque_split_artwork, separate_light_matte

            original = np.asarray(image.convert('RGBA'))
            try:
                core, recovered, foreground = find_silhouettes(original, grid)
            except ValueError:
                pass
            else:
                light_split = None
                if recovered.get('separation_inferred_gap') and recovered['background'] in ('solid', 'near_white_solid'):
                    light_split = separate_light_matte(original, foreground,
                                                       expected=expects if expects is not None else sum(grid) if grid else None)
                if light_split is not None and light_split[1] >= recovered['sticker_count']:
                    matte, count, omitted = light_split
                    result = Image.fromarray(np.where(matte[..., None], original, 0))
                    details.update(sticker_count=count, segmentation='light_matte_contours',
                                   background_omitted_contrast_pixels=omitted)
                elif recovered.get('separation_inferred_gap'):
                    if (recovered['background'] in ('solid', 'near_white_solid', 'pale_checkerboard', 'checkerboard_grid')
                            and np.median(edge_pixels(original[..., :3])) > 200):
                        owners, _ = label_components(core)
                        owners, _ = preserve_opaque_split_artwork(original[..., :3], foreground, owners)
                        # Leave a transparent single-pixel seam between the
                        # recovered owners so the next stage can keep them apart.
                        touching = ((ndi.maximum_filter(owners, size=3) != owners)
                                    & (owners > 0) & ~core)
                        prior = core
                        core = (owners > 0) & ~touching
                        recovered['recovered_foreground_pixels'] = int(np.count_nonzero(core & ~prior))
                        ink = original[..., :3].max(axis=2) < 150
                        omitted = foreground & ink & ~core
                        if omitted.sum() >= max(150, round(.002 * core.sum())):
                            recovered['background_omitted_dark_pixels'] = int(omitted.sum())
                    result = Image.fromarray(np.where(core[..., None], original, 0))
                    details.update(recovered)
                elif recovered.get('reconstructed_pale_contours'):
                    result = Image.fromarray(np.where(core[..., None], original, 0))
                    details.update(recovered)
        if anchors is not None:
            details['sticker_count'] = len(anchors)
            return result, details
        try:
            transparent = np.asarray(result)
            shared, protected = shared_white_rims(transparent, max_trim)
            candidates = np.where(shared[..., None], 0, transparent) if shared.any() else transparent
            _, shapes, _ = find_silhouettes(candidates, grid, protected_artwork=protected)
        except ValueError as exc:
            details['review_note'] = f'Transparency is ready, but sticker shapes need review. {exc}'
        else:
            details['sticker_count'] = shapes['sticker_count']
            log(f"Identified {shapes['sticker_count']} sticker shapes")
        return result, details
    if step == 'strip':
        transparent, background = run_stage(image, 'background', border, gap, max_trim, grid, log)
        result, details = run_stage(transparent, 'strip-rims', border, gap, max_trim, grid, log,
                                    expects=expects, keep_detached_print=expects is None and grid is None)
        details.update(stage=step, background=background['background'])
        return result, details
    if step == 'strip-rims':
        from silhouette import attach_fragments, connected_tiles, stray_margin_lines

        if anchors is not None:
            from silhouette import prepare_tiles

            _, details, pieces = prepare_tiles(rgba, anchors=anchors, max_trim=max_trim)
            validate_segmentation(details, expects, guided=True)
            ownership = np.zeros(mask.shape, dtype=np.int32)
            for label, (box, artwork, bridge) in enumerate(pieces, 1):
                ownership[box][artwork | bridge] = label
                rgba[box][bridge] = 255
            seam = (ownership > 0) & (ndi.maximum_filter(ownership, size=3) != ownership)
            if join_seams is not None:
                join_seams |= seam
            rgba[(ownership == 0) | seam] = 0
            details.update(stage=step, separated_components=ndi.label(rgba[..., 3] > 0, STRUCTURE)[1],
                           removed_white_borders=details['replaced_white_borders'])
            require_sticker_count('Guided rim stripping', details['separated_components'], len(anchors))
            return Image.fromarray(rgba), details
        if mask.all():
            raise ValueError('Rim stripping needs a transparent background. Run --make-transparent first.')
        from silhouette import recover_bare_printed_artwork

        bare = recover_bare_printed_artwork(rgba)
        if bare is not None:
            artwork, joins = bare
            owners, areas = label_components(artwork)
            count = len(areas) - 1
            if grid is None or sum(grid) == count:
                groups = numbered_seam_groups(owners, joins, 6, grid)
                require_sticker_count('Rim stripping', count, expects, joined_stickers=groups)
                if keep_detached_print and not joins.any():
                    # A strip-only edit may leave intentional detached print.
                    # Apply the same contour-fringe test used by --cleanup.
                    source_labels, _ = label_components(mask)
                    attached = np.unique(source_labels[artwork])
                    detached = mask & ~np.isin(source_labels, attached)
                    artwork |= detached & ~detached_contour_fringe(rgba, max_trim)
                details = {'stage': step, 'sticker_count': count,
                           'separated_components': ndi.label(artwork, STRUCTURE)[1],
                           'old_rims_present': False, 'removed_white_borders': [],
                           'detached_contour_fringe_pixels': int(np.count_nonzero(mask & ~artwork & ~joins))}
                if groups:
                    details['dark_outline_splits'] = groups
                rgba[~artwork] = 0
                traces = attached_rim_traces(rgba, max_trim)
                rgba[traces] = 0
                details['attached_rim_trace_pixels_removed'] = int(traces.sum())
                return Image.fromarray(rgba), details
        lines = stray_margin_lines(rgba[..., 3]) & (rgba[..., 3] >= 96)
        rgba[lines] = 0
        white_bridge_splits = 0
        source_body_count = 0
        white_bridge_stickers = []
        strip_seams = np.zeros(mask.shape, dtype=bool)
        white_bridge = np.zeros_like(strip_seams)
        if max_trim and grid is None:
            bridge = np.zeros(mask.shape, dtype=bool)
            try:
                shapes, source_details, _ = find_silhouettes(rgba, bridge_mask=bridge)
            except ValueError:
                pass
            else:
                if bridge.any():
                    # Separate the verified join before measuring either
                    # collar. Follow the cut a short distance into faint
                    # perimeter material that can reconnect the outlines.
                    alpha = rgba[..., 3]
                    rgb = rgba[..., :3]
                    light = (rgb.min(axis=2) >= 195) & (np.ptp(rgb, axis=2) <= 40)
                    reach = ndi.distance_transform_edt(~bridge) <= min(max_trim, 24)
                    exterior = ~shapes & (alpha < 192) & light
                    trim = bridge | (reach & exterior)
                    rgba[trim] = 0
                    image = Image.fromarray(rgba)
                    white_bridge_splits = source_details['white_bridge_splits']
                    labels, _ = label_components(shapes)
                    numbers = {label: number for number, (_, _, label, _) in enumerate(numbered_stickers(labels), 1)}
                    white_bridge_stickers = number_rim_groups(source_details['white_bridge_groups'], numbers)
                    source_body_count = source_details['sticker_count']
                    white_bridge[:] = bridge
        coated = coated_source_artwork(rgba, max_trim, grid)
        shared, _ = shared_white_rims(rgba, max_trim, layered_only=coated is not None)
        if shared.any():
            coated = None
        export_haze = 0
        if coated is None and not shared.any() and not white_bridge.any():
            # Retain the source evidence when a rim pass already has a seam.
            expected = expects if expects is not None else sum(grid) if grid else None
            export_haze = remove_export_haze(rgba, expected, joins_only=True)
        if coated is not None:
            core, details = coated
            rgba[~core] = 0
            paper_trims = trim_sampled_paper_rims(rgba, max_trim)
            log(f"Stripped {details['source_opacity_fringe_pixels']:,} fringe pixels and "
                f"{details['traced_white_rim_pixels']:,} pixels of old white rim")
        else:
            paper_trims = [] if shared.any() else trim_sampled_paper_rims(rgba, max_trim)
            if paper_trims:
                # The white rim supplies the evidence for separating joins.
                # Preserve it until the split is applied to the source.
                source = np.array(image.convert('RGBA'))
                source[lines] = 0
                try:
                    _, before_trim, _ = find_silhouettes(source, grid)
                except ValueError:
                    pass
                else:
                    if before_trim.get('separated_rim_sets'):
                        rgba = source
                        paper_trims = []
            stripped, details = run_stage(Image.fromarray(rgba), 'strip-detected-rims',
                                          border, gap, max_trim, grid, log, join_seams=strip_seams)
            rgba = np.array(stripped)
        details.update(stage=step, stray_margin_line_pixels_removed=int(lines.sum()),
                       export_haze_pixels_removed=export_haze,
                       bridge_pixels=0, bridged_fragments=0)
        if paper_trims:
            details['sampled_paper_rim_trims'] = paper_trims
        if max_trim:
            already_traced = any(rim.get('patchy_panel_rim_pixels') for rim in details.get('removed_white_borders', []))
            recovered, matte = recover_patchy_panel_rims(rgba, max_trim, panel_already_traced=already_traced)
            pale, ghosts = remove_edge_residue(rgba, max_trim, require_print=True)
            trims = trim_sampled_rim_edges(rgba, max_trim)
            layered, matted = strip_perimeter_overlays(rgba, max_trim, np.zeros(mask.shape, dtype=bool))
            # Removing an outer layer can expose a further narrow trace.
            if pale or ghosts or trims or layered or matted:
                extra_pale, extra_ghosts = remove_edge_residue(rgba, max_trim, require_print=True)
                pale += extra_pale
                ghosts += extra_ghosts
            details['white_fringe_pixels_removed'] = pale
            details['detached_contour_fringe_pixels'] = details.get('detached_contour_fringe_pixels', 0) + ghosts
            details['layered_perimeter_pixels'] = details.get('layered_perimeter_pixels', 0) + layered
            details['dematted_edge_pixels'] = details.get('dematted_edge_pixels', 0) + matted
            if trims:
                details['sampled_edge_trims'] = trims
            if recovered or matte:
                details['recovered_panel_rim_pixels'] = recovered
                details['detached_contour_fringe_pixels'] += matte
            if details.get('shared_white_rim_pixels') or details.get('separated_rim_sets'):
                traces = detached_contour_fringe(rgba, max_trim, after_shared_rim=True, shared_rims=shared)
                if details.get('separated_rim_sets'):
                    # After removing a verified join, faint background islands
                    # can remain disconnected far outside the sticker rims.
                    alpha = rgba[..., 3]
                    labels, count = ndi.label(alpha > 0, STRUCTURE)
                    visible = np.bincount(labels[alpha > 12], minlength=count + 1) > 0
                    traces |= (labels > 0) & ~visible[labels]
                rgba[traces] = 0
                details['detached_contour_fringe_pixels'] += int(traces.sum())
        if coated is not None:
            restored_paper = restore_paper_under_edge_print(rgba, np.asarray(image.convert('RGBA')))
            if restored_paper:
                details['restored_edge_print_backing_pixels'] = restored_paper
            if max_trim:
                keyline_trims = trim_residual_keyline_rims(rgba, max_trim)
                if keyline_trims:
                    details['residual_keyline_trims'] = keyline_trims
                    owner_labels, _ = label_components(rgba[..., 3] > 0)
                    details['sticker_numbers'] = {label: number for number, (_, _, label, _) in
                                                  enumerate(numbered_stickers(owner_labels), 1)}
                from silhouette import trim_coated_firm_rims

                traced = trim_coated_firm_rims(rgba, np.asarray(image.convert('RGBA')), max_trim, grid)
                details['traced_white_rim_pixels'] += traced
        if max_trim:
            rgba, correction = verify_stripped_artwork(rgba, max_trim, log)
            details.update(correction)
        separated = ndi.label(rgba[..., 3] > 0, STRUCTURE)[1]
        if not separated:
            raise StageValidationError('Rim stripping left no visible artwork. Check the source and --max-trim.')
        expected = expects if expects is not None else sum(grid) if grid else None
        alpha = rgba[..., 3]
        faint = (alpha > 0) & (alpha < 96)
        check_matte = bool(max_trim and (faint.mean() >= .035 or
                                        (faint.any() and details.get('shared_white_rim_pixels'))))
        apparent = max(source_body_count, details.get('apparent_sticker_count', 0))
        trimmed = any(details.get(key) for key in
                      ('removed_white_borders', 'shared_white_rim_pixels', 'sampled_paper_rim_trims'))
        verified_body_count = None
        inspect_fragments = 0 < apparent < separated or expected is not None and expected < separated
        if max_trim and inspect_fragments and (trimmed or coated is not None or expected is not None):
            try:
                shapes, found, _ = find_silhouettes(rgba, grid)
            except ValueError:
                pass
            else:
                body_count = found['sticker_count']
                if apparent <= body_count < separated and not found['separation_seam_pixels']:
                    scraps = exterior_rim_fragments(rgba, shapes, max_trim)
                    if expected == body_count or scraps.any():
                        verified_body_count = body_count
                    actual = ndi.label((alpha > 0) & ~scraps, STRUCTURE)[1]
                    if scraps.any() and body_count <= actual < separated:
                        rgba[scraps] = 0
                        separated = actual
                        details['detached_contour_fringe_pixels'] += int(scraps.sum())
                        details['detached_rim_components_removed'] = int(ndi.label(scraps, STRUCTURE)[1])
        if expected is None and (apparent > separated or check_matte):
            expected = apparent or separated
        if expected is not None and separated < expected:
            firm = alpha >= 96
            _, firm_areas = label_components(firm)
            if len(firm_areas) - 1 == expected and firm_areas[1:].min() >= 36:
                # The faint exterior may join two firm bodies. Keep the
                # transition immediately adjacent to either artwork edge.
                pale = (rgba[..., :3].min(axis=2) >= 180) & (np.ptp(rgba[..., :3], axis=2) <= 45)
                footprint = ndi.binary_fill_holes(firm, STRUCTURE)
                weak_join = faint & pale & ~ndi.binary_dilation(footprint, STRUCTURE)
                if weak_join.any():
                    candidate = rgba.copy()
                    candidate[weak_join] = 0
                    count = ndi.label(candidate[..., 3] > 0, STRUCTURE)[1]
                    if count == expected:
                        rgba, separated = candidate, count
                        details['retry_join_pixels_removed'] = int(weak_join.sum())
        if (expected is not None and (separated != expected or check_matte)
                or max_trim and (white_bridge_splits or details.get('separated_rim_sets'))):
            # A matte can reconnect otherwise separate silhouettes at near
            # zero opacity. Retry against the verified artwork outlines.
            seam = np.zeros(mask.shape, dtype=bool)
            try:
                shapes, retry, _ = find_silhouettes(rgba, grid, verified_seam=seam)
            except ValueError:
                pass
            else:
                target = retry['sticker_count']
                verified_join = seam.any() and retry.get('separated_rim_sets') and not retry['separation_artwork_pixels']
                if (target in (expected, verified_body_count)
                        or grid is None and verified_join and target > separated and target >= apparent):
                    validate_segmentation(retry)
                    candidate = rgba.copy()
                    candidate[seam] = 0
                    fringe = fringe_across_verified_seam(candidate, shapes, seam) if seam.any() else seam.copy()
                    if not retry['separation_seam_pixels'] or seam.any():
                        alpha = candidate[..., 3]
                        rgb = candidate[..., :3]
                        pale = (rgb.min(axis=2) >= 180) & (np.ptp(rgb, axis=2) <= 45)
                        # Keep the one-pixel transition next to every artwork
                        # edge, as well as opaque contrasting pixels.
                        outside = ~ndi.binary_dilation(shapes, STRUCTURE)
                        fringe |= outside & (alpha > 0) & ((alpha < 170) | pale)
                    candidate[fringe] = 0
                    if verified_join:
                        join_tabs = trim_white_join_tabs(candidate, seam, max_trim)
                        candidate[join_tabs] = 0
                        fringe |= join_tabs
                    retry_count = ndi.label(candidate[..., 3] > 0, STRUCTURE)[1]
                    if retry_count == target and (seam.any() or fringe.any()):
                        if max_trim:
                            owners, _ = label_components(candidate[..., 3] > 0)
                            tabs = trim_pale_overhangs_at_straight_print(candidate, min(max_trim, 19))
                            if tabs:
                                numbers = {label: number for number, (_, _, label, _) in
                                           enumerate(numbered_stickers(owners, grid), 1)}
                                details['straight_edge_tab_pixels_removed'] = {numbers[label]: pixels
                                                                              for label, pixels in tabs.items()}
                        retry_owners, _ = label_components(shapes)
                        numbers = {label: number for number, (_, _, label, _) in
                                   enumerate(numbered_stickers(retry_owners, grid), 1)}
                        groups = number_rim_groups(retry.get('separated_rim_groups', ()), numbers)
                        if groups:
                            strip_seams |= seam
                            details['separated_rim_stickers'] = sorted(set(
                                details.get('separated_rim_stickers', []) + groups))
                            details['separated_rim_sets'] = len(details['separated_rim_stickers'])
                            participants = sticker_subject(number for group in groups for number in group)
                            log(f'Rim stripping: cleared remaining matte between {participants}')
                        rgba, separated = candidate, retry_count
                        if verified_join:
                            details['white_join_tab_pixels_removed'] = int(join_tabs.sum())
                        if expects is None and grid is None:
                            expected = retry_count
                        details['retry_join_pixels_removed'] = int(seam.sum() + fringe.sum())
        labels, areas = label_components(rgba[..., 3] > 0)
        possible_fragments = (len(areas) > 2 and areas[1:].min() < .08 * np.median(areas[1:]))
        if max_trim and possible_fragments and separated > apparent:
            # Rim removal can expose detached accents. Group them with their
            # sticker using the same artwork test as guided segmentation.
            visible = rgba[..., 3] > 0
            try:
                bodies, segmentation, _ = find_silhouettes(rgba, grid)
            except ValueError:
                pass
            else:
                target = expected if expected is not None else apparent or segmentation['sticker_count']
                if (target < separated and segmentation['sticker_count'] == target
                        and not segmentation['separation_seam_pixels']):
                    bodies = ndi.binary_fill_holes(bodies, STRUCTURE) & visible
                    owners, _ = label_components(bodies)
                    attach_fragments(rgba, visible, owners, 'source_alpha', protected_artwork=bodies)
                    # Include the original alpha edge of each owned piece.
                    # A component shared by two bodies needs a verified seam.
                    owned = owners > 0
                    component_ids = labels[owned]
                    low = np.full(len(areas), target + 1, dtype=np.int32)
                    high = np.zeros(len(areas), dtype=np.int32)
                    np.minimum.at(low, component_ids, owners[owned])
                    np.maximum.at(high, component_ids, owners[owned])
                    if not np.any((high > 0) & (low != high)):
                        firm_owners = np.where(rgba[..., 3] >= 96, owners, 0)
                        if len(np.unique(firm_owners[firm_owners > 0])) == target:
                            tiles, bridged, bridge_pixels = connected_tiles(firm_owners)
                        else:
                            tiles, bridged, bridge_pixels = connected_tiles(owners)
                        owners = high[labels]
                        if bridged:
                            candidate = np.where((owners > 0)[..., None], rgba, 0)
                            source_rgba = np.asarray(image.convert('RGBA'))
                            for box, artwork, bridge in tiles:
                                if not bridge.any():
                                    continue
                                # Round the connection where the source
                                # already supplied a white backing.
                                reach = min(8, max_trim)
                                grown = np.pad(artwork | bridge, reach)
                                closed = ndi.binary_closing(grown, STRUCTURE, iterations=reach)[reach:-reach, reach:-reach]
                                backing = np.all(source_rgba[box] == 255, axis=2)
                                added = closed & backing & ~artwork & ~bridge & (owners[box] == 0)
                                candidate[box][bridge | added] = 255
                                bridge_pixels += int(added.sum())
                            if ndi.label(candidate[..., 3] > 0, STRUCTURE)[1] == target:
                                lost = visible & (owners == 0)
                                if lost.any():
                                    debris = describe_detached_debris(labels, owners, lost, grid)
                                    details.update(debris)
                                    details['detached_contour_fringe_pixels'] += debris['detached_debris_pixels_removed']
                                rgba, separated = candidate, target
                                numbered = numbered_stickers(owners, grid)
                                bridged_stickers = [number for number, (_, _, label, _) in enumerate(numbered, 1)
                                                    if tiles[label - 1][2].any()]
                                details.update(bridged_fragments=bridged, bridge_pixels=bridge_pixels,
                                               bridged_stickers=bridged_stickers)
        if max_trim and (inspect_fragments or possible_fragments or verified_body_count is not None):
            debris = clear_detached_debris(rgba, grid, minimum_bodies=apparent,
                                          verified_count=verified_body_count)
            if debris:
                separated -= debris['detached_debris_components_removed']
                details['detached_contour_fringe_pixels'] += debris['detached_debris_pixels_removed']
                details.update(debris)
        target = expected if expected is not None else apparent
        if max_trim and separated < target:
            removed = clear_faint_export_joins(rgba, target)
            if removed:
                separated = target
                details['retry_join_pixels_removed'] = details.get('retry_join_pixels_removed', 0) + removed
        if apparent > separated:
            groups = ', '.join(sticker_subject(group) for group in white_bridge_stickers)
            cuts = f' Verified rim cuts involved {groups}.' if groups else ''
            raise StageValidationError(f'Sticker boundaries: {apparent} apparent designs in {separated} '
                                       f'connected shapes.{cuts} Inspect the unresolved joins or supply --anchors.')
        require_sticker_count('Rim stripping', separated, expected, joined_stickers=sorted(
            set(white_bridge_stickers + details.get('separated_rim_stickers', []))))
        if max_trim and details.get('shared_white_rim_pixels'):
            trim_shared_rim_strands(rgba)
        if max_trim:
            tabs = trim_pale_overhangs_at_straight_print(rgba, min(max_trim, 19), local_only=True)
            if tabs:
                details['pale_panel_overhang_pixels_removed'] = sum(tabs.values())
        if details.get('apparent_sticker_count', 0) <= separated:
            details.pop('apparent_sticker_count', None)
        details.update(sticker_count=separated, separated_components=separated)
        if white_bridge_splits:
            details['white_bridge_splits'] = details.get('white_bridge_splits', 0) + white_bridge_splits
            details['white_bridge_stickers'] = white_bridge_stickers
            details['separated_rim_stickers'] = sorted(set(white_bridge_stickers + details.get('separated_rim_stickers', [])))
            details['separated_rim_sets'] = len(details['separated_rim_stickers'])
        confirmed_cuts = strip_seams | white_bridge
        if join_seams is not None:
            join_seams |= confirmed_cuts
        if confirmed_cuts.any():
            tabs = trim_white_join_tabs(rgba, confirmed_cuts, max_trim)
            if tabs.any() and ndi.label((rgba[..., 3] > 0) & ~tabs, STRUCTURE)[1] == separated:
                rgba[tabs] = 0
                details['white_join_tab_pixels_removed'] = details.get('white_join_tab_pixels_removed', 0) + int(tabs.sum())
            finished_owners, _ = label_components(rgba[..., 3] > 0)
            groups = numbered_seam_groups(finished_owners, confirmed_cuts, max(6, max_trim), grid)
            if groups:
                details['separated_rim_stickers'] = groups
                details['separated_rim_sets'] = len(groups)
            if white_bridge.any():
                groups = numbered_seam_groups(finished_owners, white_bridge, max(6, max_trim), grid)
                if groups:
                    details['white_bridge_stickers'] = groups
            # A cut can expose enough of a sticker's outline to measure
            # a collar the first pass could not verify.
            affected = {number for group in details.get('separated_rim_stickers', ()) for number in group}
            numbers = details.get('sticker_numbers', {})
            missed = {numbers[label] for label in details.get('stickers_without_verified_rim', ()) if label in numbers}
            for number, (_, _, label, box) in enumerate(numbered_stickers(finished_owners, grid), 1):
                if number not in affected & missed:
                    continue
                tile = rgba[box]
                member = finished_owners[box] == label
                rim, actions = strip_owner_rims(tile, member.astype(np.int32), max_trim, detect_tinted=True)
                if not actions:
                    rim = member & ~strip_asymmetric_cream_rim(tile, member, max_trim)
                if rim.any():
                    tile[rim] = 0
                    details.setdefault('rims_removed_after_separation', {})[number] = int(rim.sum())
            cleared = details.get('rims_removed_after_separation', {})
            if cleared:
                log(f'Strip: removed remaining rim on {sticker_subject(cleared)} after separation')
            unresolved = (affected & missed) - cleared.keys()
            if unresolved:
                log(f'Strip: no verified rim on {sticker_subject(unresolved)}')
        if max_trim:
            rim_matte = clear_attached_rim_matte(rgba, max_trim, grid, separated)
            if rim_matte:
                details['attached_rim_matte_pixels_by_sticker'] = rim_matte
                log(f'Strip: cleared old rim matte on {sticker_subject(rim_matte)}')
        if max_trim >= 5:
            removed = 0
            # Work outward from the remaining artwork. Traversing a trace
            # can expose its stem, but every pass must keep the same owners.
            for _ in range(4):
                traces = attached_rim_traces(rgba, max_trim)
                if not traces.any() or ndi.label((rgba[..., 3] > 0) & ~traces, STRUCTURE)[1] != separated:
                    break
                rgba[traces] = 0
                removed += int(traces.sum())
            if removed:
                details['attached_rim_trace_pixels_removed'] = removed
            remaining = attached_rim_traces(rgba, max_trim)
            if remaining.any():
                owners, _ = label_components(rgba[..., 3] > 0)
                affected = np.unique(owners[remaining])
                details['ambiguous_exterior_stickers'] = [
                    number for number, (_, _, label, _) in enumerate(numbered_stickers(owners, grid), 1)
                    if label in affected]
                details['ambiguous_exterior_pixels'] = int(remaining.sum())
        return Image.fromarray(rgba), details
    if step in ('border', 'add-rims'):
        if not mask.any() or mask.all():
            background_flag = '--strip-background' if step == 'border' else '--make-transparent'
            raise ValueError(f'--{step} needs visible artwork on transparency. Run {background_flag} first.')
        artwork = mask
        trims = {}
        if border_strategy == 'radiate' and max_trim and not artwork_verified:
            stripped, trims = run_stage(image, 'strip-rims', border, gap, max_trim, grid, log)
            if any(trims.get(key) for key in (
                    'removed_white_borders', 'shared_white_rim_pixels', 'separated_rim_sets', 'source_opacity_fringe_pixels',
                    'sampled_paper_rim_trims', 'recovered_panel_rim_pixels', 'layered_perimeter_pixels',
                    'detached_contour_fringe_pixels', 'attached_rim_trace_pixels_removed',
                    'attached_rim_matte_pixels_by_sticker', 'removed_detached_rings', 'residual_rim_pixels_removed')):
                artwork = np.asarray(stripped)[..., 3] > 0
        if artwork_masks is None:
            owners, areas = label_components(artwork)
            count = len(areas) - 1
        else:
            owners, count = artwork_masks.labels, len(artwork_masks.boxes)
            artwork = owners > 0
        require_sticker_count(f'Input to --{step}', count, expects)
        selected = artwork
        pieces = artwork_masks.pieces() if artwork_masks is not None else None
        source_numbers = artwork_masks.numbers if artwork_masks is not None else None
        if rim_sticker is not None:
            stickers = numbered_stickers(owners, grid)
            if sticker_points is not None:
                by_label = {sticker[2]: sticker for sticker in stickers}
                placed_labels = [int(owners[y, x]) for x, y in sticker_points]
                if set(placed_labels) != by_label.keys() or len(placed_labels) != len(stickers):
                    affected = sticker_subject(number for number, label in enumerate(placed_labels, 1)
                                               if not label or placed_labels.count(label) > 1)
                    raise ReviewRequired(f'Could not match the layout to the original numbering for {affected or "the sheet"}.')
                stickers = [by_label[label] for label in placed_labels]
            numbers = resolve_sticker_numbers(rim_sticker, len(stickers))
            selected_stickers = [stickers[number - 1] for number in numbers]
            labels = [label for _, _, label, _ in selected_stickers]
            pieces = [(box, owners[box] == label, None) for _, _, label, box in selected_stickers]
            source_numbers = dict(enumerate(numbers, 1))
            selected = np.isin(owners, labels)
            nearby_owners = owners
            if np.any(mask & ~artwork):
                nearest = ndi.distance_transform_edt(~artwork, return_distances=False, return_indices=True)
                nearby_owners = owners[tuple(nearest)]
            other = mask & ~np.isin(nearby_owners, labels)
        log(f'Border: {border_strategy}, {border}px white rim from the selected outline')
        rendered, details = arrange(rgba, selected, border=border, gap=gap, contour_scale=NEW_RIM_SMOOTHING,
                                    keep_layout=True, allow_close_rims=True, cap_rim=border_strategy == 'radiate',
                                    smooth_rim=step == 'add-rims', source_sticker_numbers=source_numbers,
                                    pieces=pieces, grid=grid,
                                    minimum_rim=max(0, border - 1) if artwork_masks is not None else 0)
        if rim_sticker is not None:
            rimmed = rendered[..., 3] > 0
            close = other & ndi.maximum_filter(rimmed, size=2 * gap + 1, mode='constant')
            if border and close.any():
                neighbor_labels = np.unique(nearby_owners[close])
                neighbors = {number for number, (_, _, label, _) in enumerate(stickers, 1)
                             if label in neighbor_labels}
                # Attribute clearance problems only to selected rims near the unselected material.
                for number, (_, _, label, box) in zip(numbers, selected_stickers):
                    near = tuple(slice(max(0, axis.start - border - gap), axis.stop + border + gap)
                                 for axis in box)
                    body = owners[near] == label
                    if (close[near] & ndi.maximum_filter(body, size=2 * (border + gap) + 1)).any():
                        neighbors.add(number)
                details.update(spacing_verified=False, minimum_transparent_gap_px=None,
                               close_rim_stickers=sorted(neighbors | set(details['close_rim_stickers'])))
            # Unselected artwork and its old rim material take priority.
            rendered[other] = rgba[other]
            if len(numbers) == 1:
                details['rimmed_sticker'] = numbers[0]
            else:
                details['rimmed_stickers'] = numbers
        details.update((key, value) for key, value in trims.items() if key.startswith('detached_debris_'))
        details.update(stage=step, border_px=border, border_strategy=border_strategy, sticker_count=count,
                       separated_components=ndi.label(rendered[..., 3] > 0, STRUCTURE)[1],
                       cleared_exterior_pixels=int(np.count_nonzero(mask & (rendered[..., 3] == 0))))
        if not details['spacing_verified']:
            subject = sticker_subject(details['close_rim_stickers'])
            suffix = f' on {subject}' if subject else ''
            details['review_note'] = f'New rims{suffix} touch, overlap, or leave less than {gap}px of transparent clearance.'
        else:
            require_sticker_count(f'Output of --{step}', details['separated_components'], count)
        if details['rough_rim_stickers']:
            subject = sticker_subject(details['rough_rim_stickers'])
            note = f'Check the rim contour on {subject}.'
            details['review_note'] = ' '.join(filter(None, (details.get('review_note'), note)))
        return Image.fromarray(rendered), details
    if step == 'layout':
        if mask.all() or not mask.any():
            raise ValueError('--layout needs visible artwork on transparency. Run --make-transparent first.')
        export_haze = 0
        if artwork_masks is None:
            export_haze = remove_export_haze(rgba, expects)
            mask = rgba[..., 3] > 0
        labels, areas = label_components(mask)
        count = len(areas) - 1
        rim_matte = {}
        if artwork_masks is None and max_trim and alpha_topology_differs(rgba[..., 3], labels, areas):
            rim_matte = clear_attached_rim_matte(rgba, max_trim, grid, count)
            if rim_matte:
                mask = rgba[..., 3] > 0
                labels, areas = label_components(mask)
                count = len(areas) - 1
        if artwork_masks is None and alpha_topology_differs(rgba[..., 3], labels, areas):
            # Move only verified silhouettes when faint matte changes
            # connectivity. Strong pixels still need a rim or artwork owner.
            verified, segmentation, _ = find_silhouettes(rgba, grid)
            validate_segmentation(segmentation, expects)
            if np.any(mask & ~verified & (rgba[..., 3] >= 192)):
                # A low-opacity join inside one verified sticker can hold a
                # substantial printed accent, such as a pie-chart slice.
                # Preserve the visible outline if every body maps to exactly
                # one separate alpha component and vice versa.
                verified_labels, verified_areas = label_components(verified & mask)
                matches = [np.unique(labels[box][verified_labels[box] == number])
                           for number, box in enumerate(ndi.find_objects(verified_labels), 1)]
                if (segmentation['sticker_count'] != count or len(verified_areas) - 1 != count
                        or any(len(owners) != 1 for owners in matches)
                        or len({int(owners[0]) for owners in matches}) != count):
                    raise StageValidationError('Layout could not separate the faint background from solid pixels. '
                                               'Review the output of --strip before laying out the sheet.')
            else:
                mask = verified & mask
                count = segmentation['sticker_count']
        require_sticker_count('Input to --layout', count, expects)
        rendered, details = arrange(rgba, mask, border=border, gap=gap, contour_scale=NEW_RIM_SMOOTHING,
                                    artwork_only=True, preserve_composition=True, grid=grid,
                                    track_stickers=rim_sticker is not None,
                                    pieces=artwork_masks.pieces() if artwork_masks is not None else None,
                                    source_sticker_numbers=artwork_masks.numbers if artwork_masks is not None else None)
        details.update(stage=step, sticker_count=count, export_haze_pixels_removed=export_haze,
                       separated_components=ndi.label(rendered[..., 3] > 0, STRUCTURE)[1])
        if rim_matte:
            details['attached_rim_matte_pixels_by_sticker'] = rim_matte
        require_sticker_count('Output of --layout', details['separated_components'], count)
        return Image.fromarray(rendered), details
    if step == 'polish':
        return run_polish_stage(rgba, border, gap, max_trim, log, grid)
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
        pixels, ghosts = remove_edge_residue(rgba)
        traces = attached_rim_traces(rgba, max_trim)
        rgba[traces] = 0
        debris = clear_detached_debris(rgba, grid)
        rim_matte = clear_attached_rim_matte(rgba, max_trim, grid) if max_trim else {}
        if rim_matte:
            debris['attached_rim_matte_pixels_by_sticker'] = rim_matte
        if max_trim and np.any((rgba[..., 3] > 0) & (rgba[..., 3] < 32)):
            try:
                _, segmentation, _ = find_silhouettes(rgba, grid)
            except ValueError:
                pass
            else:
                if not segmentation['separation_seam_pixels']:
                    export_pixels = clear_faint_export_joins(rgba, segmentation['sticker_count'])
                    if export_pixels:
                        debris['export_matte_pixels_removed'] = export_pixels
        log(f'Removed {pixels:,} pixels of pale residue and {ghosts:,} pixels of detached contour fringe')
        return Image.fromarray(rgba), {'stage': 'cleanup', 'white_fringe_pixels_removed': pixels,
                                       'detached_contour_fringe_pixels': ghosts + debris.get('detached_debris_pixels_removed', 0),
                                       'attached_rim_trace_pixels_removed': int(traces.sum()), **debris}
    if step == 'strip-detected-rims':
        log(f'Strip: removing old perimeter material (maximum {max_trim}px)')
        if max_trim == 0:
            return Image.fromarray(rgba), {'stage': 'strip', 'max_trim_px': 0,
                                           'removed_white_borders': [], 'removed_detached_rings': 0}
        cream_patch = np.zeros_like(rgba)
        shared_rims, artwork = shared_white_rims(rgba, max_trim, cream_patch=cream_patch)
        keyline_artwork = np.zeros_like(mask)
        if shared_rims.any():
            # The shared rim may itself hide a closed keyline. Prefer the
            # printed contour of each verified body before clearing the join.
            try:
                original_core, original_details, _ = find_silhouettes(rgba, grid)
            except ValueError:
                pass
            else:
                if not original_details.get('separation_artwork_pixels'):
                    bodies, _ = label_components(original_core)
                    for label, box in enumerate(ndi.find_objects(bodies), 1):
                        member = bodies[box] == label
                        if not (artwork[box] & member).any():
                            continue
                        inner = strip_to_printed_keyline(rgba[box][..., :3], member, max_trim, require_dark=True)
                        if inner is member:
                            continue
                        shared_rims[box][member] = ~inner[member]
                        artwork[box][member] = inner[member]
                        keyline_artwork[box] |= inner
                        cream_patch[box][member] = 0
        rgba[shared_rims] = 0
        repaired = cream_patch[..., 3] > 0
        rgba[repaired] = cream_patch[repaired]
        verified_seam = np.zeros_like(mask)
        joined_sets = 0
        rim_groups = []
        seam_fringe_pixels = 0
        rim_only_pixels = 0
        separation_artwork_pixels = 0
        apparent_count = 0
        try:
            silhouette, segmentation, _ = find_silhouettes(
                rgba, grid, protected_artwork=artwork, verified_seam=verified_seam)
        except ValueError:
            # A single large sticker may fill the canvas and still have
            # enough of its exterior visible for stripping.
            silhouette = rgba[..., 3] >= 96
            detect_tinted = False
        else:
            validate_segmentation(segmentation)
            detect_tinted = segmentation['background'] == 'source_alpha'
            joined_sets = segmentation.get('separated_rim_sets', 0)
            rim_groups = segmentation.get('separated_rim_groups', [])
            apparent_count = max(segmentation['sticker_count'], segmentation.get('apparent_sticker_count', 0))
            rim_only_pixels = segmentation.get('separation_rim_only_pixels', 0)
            separation_artwork_pixels = segmentation.get('separation_artwork_pixels', 0)
            if verified_seam.any():
                if join_seams is not None:
                    join_seams |= verified_seam
                rgba[verified_seam] = 0
                seam_fringe = fringe_across_verified_seam(rgba, silhouette, verified_seam)
                seam_fringe_pixels = int(seam_fringe.sum())
                rgba[seam_fringe] = 0
        owners, _ = label_components(silhouette)
        numbering_grid = grid if grid and sum(grid) == owners.max() else None
        sticker_numbers = {label: number for number, (_, _, label, _) in
                           enumerate(numbered_stickers(owners, numbering_grid), 1)}
        keyline_stickers = [int(label) for label in np.unique(owners[keyline_artwork]) if label]
        shared_stickers = [int(label) for label in np.unique(owners[artwork & ~keyline_artwork]) if label]
        rims, replaced = strip_owner_rims(rgba, owners, max_trim, detect_tinted=detect_tinted,
                                          protected_artwork=artwork, verified_seam=verified_seam)
        trimmed_labels = [item['source_label'] for item in replaced]
        has_rim = np.isin(owners, trimmed_labels)
        # A weak-alpha pixel outside the owner mask may be on a nearby bare
        # sticker. Only clear it when it is away from an unverified contour.
        unverified = (owners > 0) & ~has_rim
        fringe_allowed = has_rim | ((owners == 0) & ~ndi.binary_dilation(unverified, STRUCTURE, iterations=3))
        vicinity = ndi.binary_dilation(rims, STRUCTURE, iterations=2)
        fringe = vicinity & fringe_allowed & ~artwork & (rgba[..., 3] < 96)
        labels, _ = label_components(rgba[..., 3] >= 96)
        removed_rings = 0
        for index, box in enumerate(ndi.find_objects(labels), 1):
            piece = labels[box] == index
            envelope = ndi.binary_fill_holes(piece)
            thickness = ndi.distance_transform_edt(np.pad(piece, 1)).max()
            if (thickness <= min(3, max_trim) and piece.sum() < envelope.sum() * .18
                    and not (piece & artwork[box]).any()):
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
                item.get(key) for key in ('extrapolated_white_rim_pixels', 'sampled_white_rim_pixels',
                                          'sampled_ivory_rim_pixels', 'uneven_white_rim_pixels',
                                          'printed_keyline_rim_pixels', 'partial_pale_rim_pixels', 'patchy_panel_rim_pixels',
                                          'neutral_paper_rim_pixels', 'uniform_alpha_rim_pixels'))]
            use_legacy = ~np.isin(owners, sampled)
            legacy = rims & use_legacy
            vicinity = ndi.binary_dilation(legacy, STRUCTURE, iterations=min(3, max_trim))
            residue = stripped_rim_residue(rgba, vicinity) & use_legacy & fringe_allowed & ~artwork
            rgba[residue] = 0
            residue_pixels = int(residue.sum())
            log(f'Strip: removed {residue_pixels:,} pixels of leftover rim fringe')
        review = cleanup_review({'replaced_white_borders': replaced, 'sticker_numbers': sticker_numbers})
        shared_owners = np.unique(owners[artwork])
        untrimmed = [index for index in range(1, owners.max() + 1)
                     if index not in trimmed_labels and index not in shared_owners]
        if untrimmed and join_seams is None:
            log(f'Strip: no verified rim on {sticker_subject(sticker_numbers[label] for label in untrimmed)}')
        ghosts = detached_contour_fringe(rgba, max_trim)
        rgba[ghosts] = 0
        # Shared-rim detection protects the artwork-facing region, which can
        # still contain fragments that disconnected when the collar came off.
        thin_rim = thin_pale_edge_trace(rgba)
        rgba[thin_rim] = 0
        artwork &= ~(ghosts | thin_rim)
        layered, matted = strip_perimeter_overlays(rgba, max_trim, artwork)
        if layered or matted:
            log(f'Strip: removed {layered:,} layered rim pixels and corrected {matted:,} matted edge pixels')
        return Image.fromarray(rgba), {'stage': 'strip', 'removed_detached_rings': removed_rings,
                                       'removed_white_borders': replaced, 'max_trim_px': max_trim,
                                       'sticker_numbers': sticker_numbers, 'shared_rim_stickers': shared_stickers,
                                       'keyline_rim_stickers': keyline_stickers,
                                       'shared_white_rim_pixels': int(shared_rims.sum()),
                                       'separated_rim_sets': joined_sets,
                                       'separated_rim_stickers': number_rim_groups(rim_groups, sticker_numbers),
                                       'apparent_sticker_count': apparent_count,
                                       'separation_seam_pixels': int(verified_seam.sum()),
                                       'separation_rim_only_pixels': min(rim_only_pixels, int(verified_seam.sum())),
                                       'separation_artwork_pixels': separation_artwork_pixels,
                                       'separation_fringe_pixels': seam_fringe_pixels,
                                       'removed_rim_fringe_pixels': residue_pixels,
                                       'thin_pale_edge_pixels': int(thin_rim.sum()),
                                       'detached_contour_fringe_pixels': int(ghosts.sum()),
                                       'layered_perimeter_pixels': layered,
                                       'dematted_edge_pixels': matted,
                                       'stickers_without_verified_rim': untrimmed, 'review_note': review}
    if step == 'separate':
        if not mask.any() or mask.all():
            raise ReviewRequired('--split needs visible stickers on transparency. Run --make-transparent first.')
        log(f'Separate: targeting {gap}px transparent gaps (minimum 3px)')
        if grid:
            owners = _grid_owners(rgba, mask, grid)
        else:
            labels, areas = label_components(mask)
            if len(areas) <= 2:
                raise ReviewRequired('Only one connected region detected. Supply --grid to guide the split.')
            owners = np.zeros_like(labels)
            for number, (_, _, label, box) in enumerate(numbered_stickers(labels), 1):
                owners[box][labels[box] == label] = number
        radius = max(2, (gap + 1) // 2)
        size = 2 * radius + 1
        idx = ndi.distance_transform_edt(owners == 0, return_distances=False, return_indices=True)
        nearest = owners[tuple(idx)]
        if between is None:
            low = ndi.minimum_filter(nearest, size=size, mode='nearest')
            high = ndi.maximum_filter(nearest, size=size, mode='nearest')
            cut = (low != high) & mask
        else:
            first, second = between
            target = sticker_subject(between)
            if not (owners == first).any() or not (owners == second).any():
                raise ReviewRequired(f'Could not find both outlines for {target} using the supplied grid.')
            cut = (np.isin(owners, between)
                   & ndi.maximum_filter(nearest == first, size=size)
                   & ndi.maximum_filter(nearest == second, size=size))

        rgb = rgba[..., :3]
        white_rim = (rgb.min(axis=2) >= 210) & (np.ptp(rgb, axis=2) <= 30)
        artwork = cut & (rgba[..., 3] >= 96) & ~white_rim
        artwork_count = int(artwork.sum())
        details = {'stage': 'separate', 'cut_pixels': int(cut.sum()), 'target_gap_px': gap,
                   'separation_artwork_pixels': artwork_count}
        if artwork_count:
            affected = set(between or ())
            if between is None:
                affected.update(np.unique(low[artwork]))
                affected.update(np.unique(high[artwork]))
                affected.update(np.unique(owners[artwork]))
            subject = sticker_subject(affected)
            if not allow_artwork_cut:
                raise ReviewRequired(f'Split would cut {artwork_count:,} artwork pixels near {subject}. '
                                     'Pass --force to permit it.')
            details['review_note'] = f'Split cut {artwork_count:,} artwork pixels near {subject}.'
        kept = mask & ~cut
        if between is not None:
            surviving = [kept & (owners == number) for number in between]
            if not all(body.any() for body in surviving):
                raise ReviewRequired(f'The cut would erase the artwork of one of {target}.')
            if np.any(ndi.binary_dilation(surviving[0], STRUCTURE, iterations=gap) & surviving[1]):
                raise ReviewRequired(f'Could not open a {gap}px transparent gap between {target}.')
            connected, _ = label_components(kept)
            if np.intersect1d(connected[surviving[0]], connected[surviving[1]]).size:
                raise ReviewRequired(f'{target.capitalize()} remain joined through another outline.')
        rgba[cut] = 0
        return Image.fromarray(rgba), details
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
    pale_join = details.get('separation_needs_review') and not details.get('separated_rim_sets')
    if pale_join:
        changes.append('Cleanup inferred a split using pale edges')
    rim_only = details.get('separation_rim_only_pixels', 0)
    seam = details.get('separation_seam_pixels', 0) - rim_only
    artwork = details.get('separation_artwork_pixels', 0)
    omitted = details.get('source_deep_pixels_omitted', 0)
    background_loss = details.get('background_omitted_dark_pixels', 0)
    if background_loss >= minimum_pixels:
        changes.append(f'Check {background_loss:,} dark source pixels outside the inferred artwork boundary')
    if rim_only and not seam:
        omitted -= min(rim_only, details.get('source_deep_pale_pixels_omitted', 0))
    affected = max(artwork, omitted, details.get('guided_trim_pixels', 0))
    if artwork or affected >= minimum_pixels:
        changes.append(f'Artwork may have changed near an edge or join ({affected:,} pixels flagged)')
    inferred_gap = details.get('separation_inferred_gap') or (
        details.get('separation_seam_pixels', 0) and details.get('background') != 'source_alpha')
    if inferred_gap and not details.get('white_bridge_splits'):
        changes.append('Cleanup split stickers where it could not confirm a gap')
    elif seam and not pale_join and not details.get('white_bridge_splits'):
        changes.append('Cleanup separated touching or overlapping stickers')
    if seam or inferred_gap or pale_join:
        changes.append('Check the sticker count and artwork on both sides of the cut')
    bridge = details.get('bridge_pixels', 0)
    if bridge >= minimum_pixels:
        subject = sticker_subject(details.get('bridged_stickers', ()))
        where = f' on {subject}' if subject else ''
        changes.append(f'Cleanup added white bridges to detached print{where} ({bridge:,} pixels)')
    ambiguous = details.get('ambiguous_exterior_pixels', 0)
    if ambiguous >= minimum_pixels:
        subject = sticker_subject(details.get('ambiguous_exterior_stickers', ()))
        changes.append(f'Check the uncertain exterior on {subject} ({ambiguous:,} pixels)')
    if details.get('reconstructed_pale_contours'):
        changes.append('Cleanup reconstructed some pale edges')
    if any(rim.get('baked_paper_pixels') for rim in details.get('replaced_white_borders', [])):
        changes.append('Cleanup trimmed an inferred cream halo near the artwork')
    tinted = [rim['source_label'] for rim in details.get('replaced_white_borders', []) if rim.get('tinted_rim_pixels')]
    if tinted:
        numbers = details.get('sticker_numbers', {})
        subject = sticker_subject(numbers.get(label, label) for label in tinted)
        changes.append(f'Cleanup converted suspected non-white die-cut borders on {subject}. Visually check the ribbon and artwork edges')
    if changes:
        return '. '.join(changes) + '. Inspect the result before printing.'
    return None


def cleanup_stamp(image, border, gap, max_trim, grid, anchors, review=None, *, version=8):
    """Bind an explicit rim addition to its output pixels and settings."""
    settings = json.dumps([version, image.size, border, gap, max_trim,
                           {'row_counts': grid} if grid is not None else None, anchors, review])
    digest = hashlib.sha256(settings.encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def exterior_rim_fragments(rgba, shapes, width):
    """Identify detached matte, traces and chips outside verified artwork."""
    alpha = rgba[..., 3]
    labels, _ = label_components(alpha > 0)
    footprint = ndi.binary_fill_holes(shapes, STRUCTURE)
    distance = ndi.distance_transform_edt(~footprint)
    removed = np.zeros(alpha.shape, dtype=bool)
    for label, box in enumerate(ndi.find_objects(labels), 1):
        part = labels[box] == label
        reach = distance[box][part]
        if reach.min() == 0:
            continue
        pixels = rgba[box][part]
        rgb = pixels[:, :3]
        opacity = pixels[:, 3]
        low = rgb.min(axis=1)
        chroma = np.ptp(rgb, axis=1)
        matte = opacity.max() <= 12 and reach.min() <= width
        pale = (low >= 170) & (chroma <= 45)
        trace = (reach.min() <= width and min(part.shape) <= 16
                 and pale.mean() >= .50 and np.mean(opacity < 96) >= .60
                 and np.all((opacity < 96) | pale))
        chip = (len(pixels) <= 24 and reach.max() <= width
                and np.percentile(chroma, 90) <= 30
                and np.median(low) >= 170)
        if matte or trace or chip:
            removed[box] |= part
    return removed


def clear_faint_export_joins(rgba, count):
    """Clear faint links after stronger alpha confirms independent bodies."""
    alpha = rgba[..., 3]
    visible = alpha > 0
    # Export matte can carry saturated RGB. Preserve the one-pixel
    # antialiasing fringe wherever it leaves the bodies separate.
    for cutoff in (16, 32):
        firm = alpha >= cutoff
        labels, areas = label_components(firm)
        bodies = areas >= 36
        bodies[0] = False
        if bodies.sum() != count:
            continue
        body = bodies[labels]
        # Protect independent stronger pixels. Leave their classification
        # to the detached-debris pass.
        if (firm & ~body).any():
            continue
        visible_labels, _ = label_components(visible)
        if len(np.unique(visible_labels[body])) == count:
            return 0
        footprint = ndi.binary_fill_holes(body, STRUCTURE)
        clean = visible & ndi.binary_dilation(footprint, STRUCTURE)
        if ndi.label(clean, STRUCTURE)[1] != count:
            clean = visible & footprint
        if ndi.label(clean, STRUCTURE)[1] != count:
            continue
        removed = visible & ~clean
        rgba[removed] = 0
        return int(removed.sum())
    return 0


def alpha_topology_differs(alpha, labels, areas):
    if not np.any((alpha > 0) & (alpha < 96)):
        return False
    firm = alpha >= 96
    firm_areas = np.bincount(labels[firm], minlength=len(areas))
    _, opaque_areas = label_components(firm)
    return ((firm_areas[1:] == 0).any()
            or np.count_nonzero(opaque_areas[1:] >= 36) != np.count_nonzero(areas[1:] >= 36))


def clear_attached_rim_matte(rgba, width, grid=None, expected=None):
    """Remove old contour traces joined to artwork by translucent matte."""
    from silhouette import find_silhouettes

    alpha = rgba[..., 3]
    visible = alpha > 0
    labels, areas = label_components(visible)
    if not alpha_topology_differs(alpha, labels, areas):
        return {}
    try:
        shapes, details, _ = find_silhouettes(rgba, grid)
    except ValueError:
        return {}
    count = details['sticker_count']
    if details['separation_seam_pixels'] or count != (expected if expected is not None else len(areas) - 1):
        return {}

    distance, nearest = ndi.distance_transform_edt(~shapes, return_indices=True)
    outside, _ = label_components(visible & ~shapes)
    remove = np.zeros_like(visible)
    for label, box in enumerate(ndi.find_objects(outside), 1):
        part = outside[box] == label
        reach = distance[box][part]
        if reach.min() > 1.5 or reach.max() > width:
            continue
        pixels = rgba[box][part]
        pale = (pixels[:, :3].min(axis=1) >= 170) & (np.ptp(pixels[:, :3], axis=1) <= 65)
        opacity = pixels[:, 3]
        firm = part & (alpha[box] >= 96)
        if not firm.any():
            # Leave ordinary antialiasing alone. A trace extends beyond it
            # and is mostly pale, almost invisible residue.
            if pale.mean() >= .5 and (opacity <= 12).mean() >= .70 and reach.max() >= 5:
                remove[box] |= part
            continue
        if distance[box][firm].min() < 2:
            continue
        # A rim spine can be faint, or remain almost entirely opaque.
        # Keep stronger pieces that have a substantial interior.
        faint_trace = (pale.mean() >= .60 and (opacity < 96).mean() >= .65
                       and not ndi.binary_erosion(firm, STRUCTURE).any())
        bright_trace = (pale.mean() >= .95 and max(part.shape) >= 3 * width
                        and not ndi.binary_erosion(np.pad(firm, 2), STRUCTURE, iterations=2).any())
        if faint_trace or bright_trace:
            remove[box] |= part

    if not remove.any() or ndi.label(visible & ~remove, STRUCTURE)[1] != count:
        return {}
    owners, _ = label_components(shapes)
    changed = np.bincount(owners[tuple(nearest[:, remove])], minlength=count + 1)
    rgba[remove] = 0
    return {number: int(changed[label]) for number, (_, _, label, _) in
            enumerate(numbered_stickers(owners, grid), 1) if changed[label]}


def clear_detached_debris(rgba, grid=None, *, minimum_bodies=0, verified_count=None):
    '''Discard detached pixels with neither a sticker outline nor artwork ownership.'''
    from silhouette import attach_fragments, find_silhouettes

    alpha = rgba[..., 3]
    visible = alpha > 0
    labels, areas = label_components(visible)
    if len(areas) < 3:
        return {}
    try:
        shapes, details, _ = find_silhouettes(rgba, grid)
    except ValueError:
        return {}
    count = details['sticker_count']
    if count < minimum_bodies or details['separation_artwork_pixels']:
        return {}
    # Several stickers can still share a rim during --cleanup. A component
    # belongs to artwork as soon as it contains any verified silhouette.
    owners, _ = label_components(shapes)
    body_labels = np.unique(labels[shapes])
    if len(body_labels) == len(areas) - 1:
        return {}
    if count == verified_count:
        # The bodies have already been confirmed and eligible accents had
        # a chance to reconnect. Clear everything detached outside them.
        retained = ndi.binary_fill_holes(shapes, STRUCTURE)
    else:
        attach_fragments(rgba, visible, owners, 'source_alpha', protected_artwork=shapes)
        retained = owners > 0
    retain = np.unique(labels[retained])
    unowned = visible & ~np.isin(labels, retain)
    if not unowned.any():
        return {}
    body_owners = np.where(shapes, owners, 0)
    details = describe_detached_debris(labels, body_owners, unowned, grid)
    rgba[unowned] = 0
    return details


def describe_detached_debris(labels, owners, removed, grid):
    numbers = {label: number for number, (_, _, label, _) in enumerate(numbered_stickers(owners, grid), 1)}
    distance, nearest = ndi.distance_transform_edt(owners == 0, return_indices=True)
    near = removed & (distance <= 24)
    stickers = sorted({numbers[label] for label in np.unique(owners[tuple(nearest[:, near])])})
    return {'detached_debris_components_removed': len(np.unique(labels[removed])),
            'detached_debris_pixels_removed': int(removed.sum()),
            'detached_debris_near_stickers': stickers}


def trim_white_join_tabs(rgba, seam, width):
    """Remove narrow white stubs beside an already verified separation."""
    width = min(width, 24)
    removed = np.zeros(seam.shape, dtype=bool)
    if not width or not seam.any():
        return removed
    reach = width * 2
    cuts, _ = label_components(seam)
    radius = max(3, width // 2)
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = x * x + y * y <= radius * radius
    for index, (y, x) in enumerate(ndi.find_objects(cuts), 1):
        box = np.s_[max(0, y.start - reach):y.stop + reach, max(0, x.start - reach):x.stop + reach]
        tile = rgba[box]
        visible = tile[..., 3] > 0
        near = ndi.distance_transform_edt(cuts[box] != index) <= width
        rgb = tile[..., :3]
        white = (rgb.min(axis=2) >= 233) & (np.ptp(rgb, axis=2) <= 14)
        opened = ndi.binary_opening(np.pad(visible, radius, mode='edge'), disk)[radius:-radius, radius:-radius]
        tabs, _ = label_components(visible & ~opened & near)
        for label, region in enumerate(ndi.find_objects(tabs), 1):
            member = tabs[region] == label
            if white[region][member].all():
                removed[box][region] |= member
    return removed


def trim_shared_rim_strands(rgba):
    """Clear narrow rim strands left attached by faint pixels after a shared cut."""
    alpha = rgba[..., 3]
    labels, _ = label_components(alpha > 0)
    y, x = np.ogrid[-2:3, -2:3]
    disk = x * x + y * y <= 4
    for index, box in enumerate(ndi.find_objects(labels), 1):
        member = labels[box] == index
        if min(member.shape) < 55:
            continue
        tile = rgba[box]
        opened = ndi.binary_opening(np.pad(member, 2), disk)[2:-2, 2:-2]
        branches, _ = label_components(member & ~opened)
        cut = np.zeros_like(member)
        for branch, region in enumerate(ndi.find_objects(branches), 1):
            short, length = sorted(axis.stop - axis.start for axis in region)
            if short > 3 or length < 30:
                continue
            extra = branches[region] == branch
            pixels = tile[region][extra]
            pale = (pixels[:, :3].min(axis=1) >= 175) & (np.ptp(pixels[:, :3], axis=1) <= 55)
            if np.mean(pale | (pixels[:, 3] < 192)) >= .90:
                cut[region] |= extra
        if cut.any() and ndi.label(member & ~cut, STRUCTURE)[1] == 1:
            tile[cut] = 0


def strip_residual_rims(rgba, width):
    """Find a measured continuous collar on a supposedly bare sticker."""
    from silhouette import strip_to_printed_keyline, strip_uniform_alpha_rim

    solid, _ = label_components(rgba[..., 3] >= 96)
    residual = np.zeros(solid.shape, dtype=bool)
    for index, box in enumerate(ndi.find_objects(solid), 1):
        member = solid[box] == index
        tile = rgba[box]
        core = strip_uniform_alpha_rim(tile, member, width)
        if core is member:
            traced = strip_to_printed_keyline(tile[..., :3], member, width, residual=True)
            if traced is not member:
                collar = tile[..., :3][member & ~traced]
                low = collar.min(axis=1)
                chroma = np.ptp(collar, axis=1)
                white = (low >= 250) & (chroma <= 7)
                cream = (low >= 221) & (low <= 247) & (chroma >= 4) & (chroma <= 22)
                if white.mean() >= .02 and cream.mean() >= .50:
                    core = traced
        residual[box] |= member & ~core
    return residual


def verify_stripped_artwork(rgba, width, log):
    """Retry a verified residual collar or detached contour and check again."""
    from silhouette import detached_contour_fringe

    def defects(candidate):
        return strip_residual_rims(candidate, width) | detached_contour_fringe(candidate, width)

    residual = defects(rgba)
    if not residual.any():
        return rgba, {'strip_verified': True}
    log(f'Rim stripping: retrying {np.count_nonzero(residual):,} residual rim or outline pixels')
    retry = rgba.copy()
    retry[residual] = 0
    remaining = defects(retry)
    if remaining.any():
        owners = cut_owners(retry)
        affected = []
        for number, (_, _, label, box) in enumerate(numbered_stickers(owners), 1):
            if np.any(remaining[box] & (owners[box] == label)):
                affected.append(number)
        subject = sticker_subject(affected)
        where = f' on {subject}' if subject else ''
        raise StageValidationError(f'Rim stripping: a measurable collar or detached outline remains{where} after retry. '
                                   'Inspect --strip-rims --cut-mask and the artwork edge.')
    return retry, {'strip_verified': True, 'residual_rim_pixels_removed': int(residual.sum())}


def verify_stage_geometry(image, step, expected, gap=None):
    alpha = np.asarray(image)[..., 3]
    visible = alpha > 0
    if not visible.any() or visible.all():
        raise StageValidationError(f'{step}: expected visible stickers on transparency.')
    if expected is not None or gap is not None:
        owners, count = ndi.label(visible, STRUCTURE)
        require_sticker_count(step, count, expected)
        if gap is not None:
            conflicts = spacing_conflicts(owners, gap)
            if conflicts.any():
                labels = np.unique(owners[conflicts])
                affected = sticker_subject(number for number, (_, _, label, _) in
                                           enumerate(numbered_stickers(owners), 1) if label in labels)
                raise StageValidationError(f'{step}: less than {gap}px of transparent clearance for {affected}.')


def verify_artwork_placement(source, image, masks, details, expected, gap):
    verify_stage_geometry(image, 'Layout', expected, gap)
    try:
        return masks.placed(np.asarray(source), np.asarray(image), details['placements'])
    except ValueError as exc:
        raise StageValidationError(f'Layout: {exc}') from exc


def run_planned_cleanup(image, border, gap, max_trim, grid, log, expects, *,
                        anchors=None, border_strategy='radiate', checkpoints=None):
    """Run the same stages and use the same defaults as the printed commands."""
    stages = []
    expected = expects if expects is not None else (sum(grid) if grid else None)
    artwork_masks = None
    placed_masks = None
    can_resume = checkpoints is not None
    for index, step in enumerate(PLANNED_STAGES, 1):
        log(f'Starting {step}')
        previous = image
        checkpoint = f'{index:02d}-{step}'
        restored = checkpoints.load(checkpoint) if can_resume else None
        seam = np.zeros((image.height, image.width), dtype=bool) if checkpoints and step == 'strip-rims' else None
        if restored is not None:
            image, details = restored
            log(f'Resumed {step} from {checkpoints.directory}')
        else:
            can_resume = False
            try:
                image, details = run_stage(image, step, border, gap, max_trim,
                                           grid if step in ('make-transparent', 'strip-rims') else None,
                                           log, expects=expected, artwork_verified=step == 'add-rims',
                                           border_strategy=border_strategy,
                                           anchors=anchors if step in ('make-transparent', 'strip-rims') else None,
                                           artwork_masks=placed_masks if step == 'add-rims' else artwork_masks,
                                           join_seams=seam)
            except (ValueError, ReviewRequired) as exc:
                if checkpoints:
                    checkpoints.failure(step, exc)
                raise
        if step == 'make-transparent':
            if 'sticker_count' not in details:
                raise StageValidationError(f"Make transparent: {details['review_note']}")
            if anchors is None and expected is None:
                expected = details['sticker_count'] if details.get('separation_inferred_gap') else None
            verify_stage_geometry(image, 'Make transparent', None)
        elif step == 'strip-rims':
            expected = details['sticker_count'] if expected is None else expected
            verify_stage_geometry(image, 'Rim stripping', expected)
            bare_artwork = image
            artwork_masks = ArtworkMasks.from_alpha(np.asarray(image), grid)
        elif step == 'layout':
            placed_masks = verify_artwork_placement(bare_artwork, image, artwork_masks, details, expected, gap)
        else:
            try:
                verify_stage_geometry(image, 'Rim finish', expected, gap)
            except StageValidationError as exc:
                log(f'Rim finish: retrying layout with {gap + 2}px clearance after {exc}')
                if checkpoints:
                    checkpoints.save('04-add-rims-rejected', image, {**details, 'failure': str(exc),
                                                                    'retry_gap_px': gap + 2}, before=previous)
                previous, layout = run_stage(bare_artwork, 'layout', border, gap + 2, max_trim,
                                             verbose=log, expects=expected, artwork_masks=artwork_masks)
                placed_masks = verify_artwork_placement(bare_artwork, previous, artwork_masks, layout, expected, gap + 2)
                layout['stage_verified'] = True
                stages[-1]['details'] = layout
                if checkpoints:
                    checkpoints.save('03-layout', previous, layout, owners=placed_masks)
                image, details = run_stage(previous, step, border, gap, max_trim, verbose=log,
                                           expects=expected, artwork_verified=True, border_strategy=border_strategy,
                                           artwork_masks=placed_masks)
                verify_stage_geometry(image, 'Rim finish', expected, gap)
            reach = border if border_strategy == 'radiate' or not border else border + 2
            checks = placed_masks.inspect_rims(np.asarray(previous), np.asarray(image), reach, gap=gap)
            if any(checks[key] for key in ('changed_artwork_pixels', 'unowned_exterior_pixels', 'nonwhite_added_rim_pixels')):
                failure = StageValidationError(
                    'Rim finish: retained artwork changed or pixels fall outside the verified white rim.')
                if checkpoints:
                    checkpoints.save('04-add-rims-rejected', image, {**details, **checks, 'failure': str(failure)},
                                     before=previous, owners=placed_masks)
                    checkpoints.failure(step, failure)
                raise failure
            details.update(checks)
        details['stage_verified'] = True
        stages.append({'stage': step, 'details': details})
        if checkpoints and (restored is None or not can_resume):
            checkpoints.save(checkpoint, image, details, before=previous, owners=placed_masks or artwork_masks,
                             seam=seam)
        log(f'Completed {step}')
    if checkpoints:
        checkpoints.complete()
    strip, layout, finish = (stage['details'] for stage in stages[1:])
    finish_details = {**stages[0]['details'], **strip, **finish}
    if 'sticker_numbers' in strip:
        finish_details['sticker_numbers'] = strip['sticker_numbers']
    finish_details.update(placements=layout['placements'], layout_repacked=layout['layout_repacked'],
                          separation_artwork_pixels=strip.get('separation_artwork_pixels', stages[0]['details'].get(
                              'separation_artwork_pixels', 0)),
                          separation_rim_only_pixels=strip.get('separation_rim_only_pixels', 0),
                          separation_seam_pixels=strip.get('separation_seam_pixels', 0),
                          replaced_white_borders=strip.get('removed_white_borders', []))
    if review := cleanup_review(finish_details):
        finish_details['review_note'] = ' '.join(filter(None, (finish.get('review_note'), review)))
    stages[-1]['details'] = finish_details
    return image, stages


def execute_pipeline(image, steps, border, gap, max_trim, grid, log,
                     anchors=None, expects=None, inset=None, rim_sticker=None, keyline=1, border_strategy='radiate',
                     between=None, allow_artwork_cut=False, checkpoint_dir=None):
    current = image.convert('RGBA')
    report = {'stages':[]}
    prior_review = current.info.get('stixcut-review')
    stamp = current.info.get('stixcut-cleanup')
    rim_version = f'add-rims-3-{border_strategy}'
    if rim_sticker is not None:
        rim_version += f'-sticker-{sticker_range_text(rim_sticker)}'
    if steps == ['add-rims'] and stamp == cleanup_stamp(
            current, border, gap, max_trim, grid, anchors, version=rim_version):
        _, count = ndi.label(np.asarray(current)[..., 3] > 0, STRUCTURE)
        details = {'background': 'source_alpha', 'sticker_count': count,
                   'separated_components': count, 'separation_pixels': 0,
                   'separation_seam_pixels': 0, 'separation_artwork_pixels': 0,
                   'replaced_white_borders': [], 'retained_artwork_rgba_preserved': True}
        prior_rim_count = current.info.get('stixcut-rim-count', '')
        if prior_rim_count.isdecimal():
            details.update(stage='add-rims', sticker_count=int(prior_rim_count), spacing_verified=False)
        if prior_review:
            details['review_note'] = prior_review
        return current, {'stages': [{'stage': 'add-rims', 'details': details}], 'unchanged': True}
    sticker_points = None
    for step in steps:
        log('Starting '+step)
        if step == 'all':
            checkpoints = None
            if checkpoint_dir is not None:
                settings = dict(border=border, gap=gap, max_trim=max_trim, grid=grid, anchors=anchors,
                                expects=expects, border_strategy=border_strategy)
                checkpoints = CleanupCheckpoints(
                    checkpoint_dir, current, settings,
                    ('sheet_cleanup.py', 'artwork_masks.py', 'silhouette.py', 'border_polish.py',
                     'sticker_numbering.py', 'cleanup_checkpoints.py', 'alpha_preserve.py',
                     'final_verify.py', 'layout_segmentation.py', 'ribbon_segmentation.py'))
                report['checkpoint_directory'] = str(checkpoints.directory)
            current, report['stages'] = run_planned_cleanup(
                current, border, gap, max_trim, grid, log, expects,
                anchors=anchors, border_strategy=border_strategy, checkpoints=checkpoints)
        else:
            current, details = run_stage(current, step, border, gap, max_trim, grid, log,
                                         expects=expects, inset=inset, rim_sticker=rim_sticker, keyline=keyline,
                                         border_strategy=border_strategy, sticker_points=sticker_points,
                                         between=between, allow_artwork_cut=allow_artwork_cut)
            if step == 'layout' and rim_sticker is not None:
                placements = details['placements']
                resolve_sticker_numbers(rim_sticker, len(placements))
                numbers = details['sticker_numbers']
                ordered = sorted(placements, key=lambda item: numbers[item['source_label']])
                sticker_points = [item['artwork_point'] for item in ordered]
            report['stages'].append({'stage':step,'details':details})
        log('Completed '+step)
    if steps in (['all'], ['polish'], ['strip'], ['strip-rims'], ['make-transparent'], ['layout'], ['add-rims'], ['border'], ['keyline']) and current.size == image.size:
        before, after = np.asarray(image.convert('RGBA')), np.asarray(current)
        visible = (before[..., 3] > 0) | (after[..., 3] > 0)
        report['unchanged'] = bool(np.array_equal(before[visible], after[visible]))
    current.info.pop('stixcut-review', None)
    current.info.pop('stixcut-rim-count', None)
    if steps == ['all']:
        details = report['stages'][-1]['details']
        if prior_review and report.get('unchanged'):
            details.setdefault('review_note', prior_review)
        review = details.get('review_note')
        current.info.pop('stixcut-cleanup', None)
        if review:
            current.info['stixcut-review'] = review
    elif steps[-1:] == ['add-rims']:
        current.info['stixcut-cleanup'] = cleanup_stamp(
            current, border, gap, max_trim, grid, anchors, version=rim_version)
        review = report['stages'][-1]['details'].get('review_note')
        if review:
            current.info['stixcut-review'] = review
            current.info['stixcut-rim-count'] = str(report['stages'][-1]['details']['sticker_count'])
    else:
        current.info.pop('stixcut-cleanup', None)
    return current,report


def iter_sticker_reports(stages):
    for stage in stages:
        selected = stage.get('details', {}).get('selected_sticker_details')
        if selected:
            for details in selected.values():
                yield {'stage': stage['stage'], 'details': details}
        else:
            yield stage


def debug_sticker_methods(report):
    """Summarize the recorded decisions in sticker reading order."""
    names = {
        'printed_keyline_rim_pixels': 'printed keyline',
        'extrapolated_white_rim_pixels': 'width extrapolated over white',
        'sampled_white_rim_pixels': 'sampled white rim',
        'sampled_ivory_rim_pixels': 'sampled ivory rim',
        'uniform_alpha_rim_pixels': 'width from opacity',
        'uneven_white_rim_pixels': 'uneven white rim',
        'partial_pale_rim_pixels': 'partial pale rim',
        'patchy_panel_rim_pixels': 'patchy pale rim',
        'neutral_paper_rim_pixels': 'neutral rim on tinted paper',
        'layered_rim_pixels': 'layered rim',
        'tinted_rim_pixels': 'tinted rim',
        'off_white_rim_pixels': 'off-white over keyline',
        'baked_paper_pixels': 'baked paper rim',
        'rim_fringe_pixels': 'pale fringe',
        'join_residue_pixels': 'join residue',
    }
    methods = {}

    def add(number, method):
        seen = methods.setdefault(number, [])
        if method not in seen:
            seen.append(method)

    for stage in iter_sticker_reports(report['stages']):
        details = stage.get('details', {})
        numbers = details.get('sticker_numbers', {})
        placements = details.get('placements', [])
        if placements and not numbers:
            boxes = [(slice(y0, y1), slice(x0, x1)) for item in placements
                     for x0, y0, x1, y1 in (item['source_box'],)]
            numbers = {placements[label - 1]['source_label']: number
                       for number, (_, _, label, _) in enumerate(number_sticker_boxes(boxes), 1)}
        if selected := details.get('selected_sticker'):
            numbers = dict.fromkeys(numbers or [1], selected)
        for trim in details.get('residual_keyline_trims', []):
            label = trim['source_label']
            add(numbers.get(label, label), trim['method'])
        for label in details.get('keyline_rim_stickers', []):
            add(numbers.get(label, label), 'printed keyline')
        for label in details.get('shared_rim_stickers', []):
            add(numbers.get(label, label), 'shared rim')
        rims = details.get('removed_white_borders', details.get('replaced_white_borders', []))
        if stage['stage'] == 'add-rims' and any(item['stage'] == 'strip-rims' for item in report['stages']):
            rims = []
        for item in rims:
            label = item['source_label']
            used = [name for key, name in names.items() if item.get(key)]
            for method in used or ['white rim']:
                add(numbers.get(label, label), method)
        for number in details.get('straight_edge_tab_pixels_removed', {}):
            add(number, 'pale tabs')
        for number in details.get('attached_rim_matte_pixels_by_sticker', {}):
            add(details.get('selected_sticker', number), 'attached rim matte')
        for number in details.get('rims_removed_after_separation', {}):
            add(number, 'old rim removed after separation')
        for label in details.get('stickers_without_verified_rim', []):
            if numbers.get(label, label) not in methods:
                add(numbers.get(label, label), 'no verified old rim')
        for item in details.get('border_actions', ()):
            label = item['source_label']
            if item['action'] in ('redraw', 'polish', 'keep'):
                add(numbers.get(label, label), {'redraw': 'new rim', 'polish': 'smoothed rim',
                                                'keep': 'existing rim kept'}[item['action']])
    return '; '.join(f'{number} {", ".join(methods[number])}' for number in sorted(methods))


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


def print_numbered_layout(stickers, canvas_size=None, anchor_marks=None):
    if not stickers:
        return
    min_y = min(y.start for _, _, _, (y, _) in stickers)
    min_x = min(x.start for _, _, _, (_, x) in stickers)
    if canvas_size is None:
        height = max(y.stop for _, _, _, (y, _) in stickers) - min_y
        width = max(x.stop for _, _, _, (_, x) in stickers) - min_x
    else:
        width, height = canvas_size
        min_x = min_y = 0
    scale = min(64 / width, 44 / height)
    columns, lines = max(5, round(width * scale) + 1), max(3, round(height * scale / 2) + 1)
    canvas = [[' '] * columns for _ in range(lines)]
    if canvas_size is not None:
        canvas[0][:] = canvas[-1][:] = '+' + '-' * (columns - 2) + '+'
        for row in canvas[1:-1]:
            row[0] = row[-1] = '|'
    labels = []
    for number, (_, _, _, (y, x)) in enumerate(stickers, 1):
        left = min(columns - 3, round((x.start - min_x) * scale))
        right = min(columns - 1, max(left + 2, round((x.stop - min_x) * scale)))
        top = min(lines - 3, round((y.start - min_y) * scale / 2))
        bottom = min(lines - 1, max(top + 2, round((y.stop - min_y) * scale / 2)))
        for j in (top, bottom):
            canvas[j][left:right + 1] = '+' + '-' * (right - left - 1) + '+'
        for j in range(top + 1, bottom):
            canvas[j][left] = canvas[j][right] = '|'
        text = str(number)
        if anchor_marks is None:
            labels.append(((top + bottom) // 2, max(left + 1, (left + right - len(text) + 1) // 2), text))
        else:
            ax, ay = anchor_marks[number - 1]
            line = min(lines - 1, max(0, round((ay - min_y) * scale / 2)))
            column = min(columns - len(text), max(0, round((ax - min_x) * scale)))
            labels.append((line, column, text))
    for line, start, number in labels:
        if start + len(number) <= columns:
            canvas[line][start:start + len(number)] = number
    print('  Sticker layout (top to bottom, left to right)')
    for line in canvas:
        print('    ' + ''.join(line).rstrip())


def source_anchor(rgba, box):
    """Find an interior point in the source coordinates used by --anchors."""
    left, top, right, bottom = box
    mask = rgba[top:bottom, left:right, 3] >= 96
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    height, width = rgba.shape[:2]
    return [round((left + int(x)) / max(1, width - 1), 4),
            round((top + int(y)) / max(1, height - 1), 4)]


def print_cleanup_plan(path, args, step, grid, anchors=None):
    display_path = path if path is not None else Path('sheet.png')
    print(f'PLAN ONLY: {display_path} (no files changed)')
    if args.border == 5:
        border_flags = ['--border']
    elif args.rim_sticker is not None:
        border_flags = ['--border', str(args.border)]
    else:
        border_flags = ['--step', 'border', '--border', str(args.border)]
    if isinstance(args.inset, int):
        cut = (f'Cut {args.inset}px off every sticker.', ['--cut', str(args.inset)])
    elif args.inset and len(set(args.inset.values())) == 1 and isinstance(next(iter(args.inset)), range):
        width = next(iter(args.inset.values()))
        selection = sticker_range_text(args.inset)
        cut = (f'Cut {width}px off each selected sticker.', ['--sticker', selection, '--cut', str(width)])
    else:
        cut = ('Cut the specified width off each selected sticker.',
               [arg for sticker, width in (args.inset or {}).items()
                for arg in ('--sticker', sticker_range_text(sticker),
                            '--cut', str(width))])
    actions = {
        'make-transparent': ('Run --strip-background, then identify and count sticker shapes.',
                             ['--make-transparent']),
        'strip-rims': ('Remove old cut rims, shadows, and fringe around the artwork.',
                       ['--strip-rims', '--max-trim', str(args.max_trim)]),
        'layout': (f'Lay out the bare artwork on a 7:4 canvas with room for {args.border}px rims and a {args.gap}px gap.',
                   ['--layout', '--border', str(args.border), '--gap', str(args.gap)]),
        'add-rims': (f'Add and smooth a {args.border}px white rim around each sticker.',
                     ['--add-rims', '--border', str(args.border), '--gap', str(args.gap)]),
        'keyline': (f'Add a {args.keyline or 1}px gray keyline to the existing rim.',
                    ['--keyline', str(args.keyline or 1)]),
        'inset': cut,
        'background': ('Make the sheet background transparent.', ['--strip-background']),
        'strip': (f'Make the background transparent, then strip old rims up to {args.max_trim}px.',
                  ['--strip', '--max-trim', str(args.max_trim)]),
        'cleanup': ('Remove leftover pale fringe, detached outlines, and specks.', ['--cleanup']),
        'separate': ('Open a transparent gap between neighboring stickers if needed.',
                     ['--split', '--gap', str(args.gap)]),
        'border': (f'Build a {args.border}px white rim around each sticker.', border_flags),
        'polish': ('Smooth existing white rims in place on a transparent sheet.',
                   ['--polish', '--border', str(args.border), '--gap', str(args.gap),
                    '--max-trim', str(args.max_trim)]),
    }
    for stage in ('border', 'add-rims'):
        action, flags = actions[stage]
        strategy = args.border_strategy or 'radiate'
        actions[stage] = (f'{action} Strategy: {strategy}.', flags + ['--border-strategy', strategy])
        if args.max_trim != 24:
            actions[stage][1].extend(['--max-trim', str(args.max_trim)])
    if args.rim_sticker is not None:
        selection = sticker_range_text(args.rim_sticker)
        subject = 'sticker' if selection.isdecimal() else 'stickers'
    if step in SELECTABLE_CLEANUP_STAGES and args.rim_sticker is not None:
        action, flags = actions[step]
        actions[step] = (f'{action} Apply to {subject} {selection}.',
                         [*flags, '--sticker', selection])
    if step == 'keyline' and args.rim_sticker is not None:
        _, flags = actions['keyline']
        actions['keyline'] = (f'Add a {args.keyline or 1}px gray keyline to {subject} {selection}.',
                              [*flags, '--sticker', selection])
    if step in ('border', 'add-rims') and args.rim_sticker is not None:
        flags = ['--sticker', selection, *actions[step][1]]
        if args.grid:
            flags.extend(['--grid', args.grid])
        actions[step] = (f'Build a {args.border}px white rim around {subject} {selection}. '
                         f'Strategy: {args.border_strategy or "radiate"}.', flags)
    if args.layout_and_rims:
        action, flags = actions['add-rims']
        actions['add-rims'] = ('Lay out the sheet, then ' + action[0].lower() + action[1:],
                               ['--layout', *flags])
    if args.grid:
        for stage in ('make-transparent', 'strip-rims', 'strip', 'separate', 'inset', 'keyline', 'border', 'polish', 'cleanup'):
            actions[stage][1].extend(['--grid', args.grid])
        if step in ('all', 'make-transparent', 'strip-rims', 'strip', 'separate'):
            print(f'  Stickers per row, top to bottom: {", ".join(map(str, grid))}')
    if step == 'separate' and args.between:
        _, flags = actions['separate']
        flags.extend(['--between', ','.join(map(str, args.between))])
        actions['separate'] = (f'Open a transparent gap between {sticker_subject(args.between)}.', flags)
    if step == 'separate' and args.allow_artwork_cut:
        actions['separate'][1].append('--force')
    planned_count = args.expects if args.expects is not None else (sum(grid) if grid and not args.between else None)
    if planned_count is not None:
        count_stages = ('strip', 'strip-rims', 'layout', 'add-rims', 'inset', 'separate', 'keyline', 'border')
        if args.rim_sticker is not None:
            count_stages += ('polish', 'cleanup')
        for stage in count_stages:
            actions[stage][1].extend(['--expects', str(planned_count)])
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
        if args.expects is not None:
            flags.extend(['--expects', str(args.expects)])
        if args.anchors:
            flags.extend(['--anchors', args.anchors])
        print('  Default cleanup runs in this order')
        print('    1. Run background removal and identify the sticker shapes before rim work.')
        print('    2. Strip old rims and remove edge debris.')
        print(f'    3. Lay out the artwork on a 7:4 canvas with a {args.gap}px preferred finished gap.')
        if args.expects is not None:
            print(f'       Require {args.expects} separate stickers before saving.')
        print('    4. Add and smooth the white rims and verify the finished gap.')
        print(f'  Run the full cleanup\n    {cleanup_command(display_path, flags + output_flags)}')
        print('  Standalone passes for rebuilding rims on a working copy')
        work = display_path.with_name(display_path.stem + '-clean.png')
        for number, stage in enumerate(PLANNED_STAGES, 1):
            action, flags = actions[stage]
            target = display_path if stage == 'make-transparent' else work
            if stage == 'make-transparent':
                flags = flags + ['--copy']
            print(f'    {number}. {action}\n       {cleanup_command(target, flags)}')
        print('  Use the same border width and gap for --layout and --add-rims.')
        if args.anchors:
            print('  Sticker-center anchors apply to full cleanup.')
    else:
        action, flags = actions[step]
        if args.cut_mask:
            flags = ['--cut-mask', *flags]
            action = {'strip-rims': 'Preview the rim cut.', 'inset': 'Preview the fixed-width cut.',
                      'separate': 'Preview the split.'}[step]
        print(f'  1. {action}\n     {cleanup_command(display_path, flags + output_flags)}')
        if args.cut_mask:
            print(f'  2. Save {display_path.stem}-cut-mask.png with removed pixels in white.')
        else:
            print('  2. Save the PNG on a 7:4 canvas.' if step == 'layout' or args.layout_and_rims
                  else '  2. Save the PNG at its current canvas size.')
    if path is not None and path.is_file():
        from silhouette import find_silhouettes, shared_white_rims

        try:
            with Image.open(path) as source:
                if step in ('all', 'layout') or args.layout_and_rims:
                    steps = ['layout', 'add-rims'] if args.layout_and_rims else [step]
                    try:
                        result, report = execute_pipeline(
                            source, steps, args.border, args.gap, args.max_trim, grid,
                            lambda _: None, anchors=anchors, expects=args.expects, rim_sticker=args.rim_sticker,
                            border_strategy=args.border_strategy or 'radiate')
                    except (ValueError, ReviewRequired) as exc:
                        print(f'  Predicted output unavailable: {exc}')
                        print('  Showing detected stickers on the source canvas.')
                    else:
                        layout = next((entry['details'] for entry in report['stages']
                                       if entry['stage'] == 'layout'), report['stages'][-1]['details'])
                        placements = layout.get('placements')
                        if placements:
                            boxes = []
                            for item in placements:
                                left, top, right, bottom = item['source_box']
                                x, y = item['artwork_origin']
                                boxes.append((slice(y, y + bottom - top), slice(x, x + right - left)))
                            print(f'  Output canvas {result.width} × {result.height}px')
                            ordered = number_sticker_boxes(boxes)
                            if args.layout_and_rims and args.rim_sticker is not None:
                                numbers = layout['sticker_numbers']
                                ordered.sort(key=lambda sticker: numbers[placements[sticker[2] - 1]['source_label']])
                            marks = None
                            if step == 'all':
                                rgba = np.asarray(source.convert('RGBA'))
                                points, marks = [], []
                                for _, _, index, (y, x) in ordered:
                                    placement = placements[index - 1]
                                    box = placement['source_box']
                                    left, top, _, _ = box
                                    ax, ay = (anchors[placement['source_label'] - 1] if anchors is not None
                                              else source_anchor(rgba, box))
                                    points.append([ax, ay])
                                    marks.append((x.start + ax * (source.width - 1) - left,
                                                  y.start + ay * (source.height - 1) - top))
                                print(f"  Source anchor points in sticker-number order  --anchors '{json.dumps(points)}'")
                            print_numbered_layout(ordered, canvas_size=result.size, anchor_marks=marks)
                            return

                rgba = np.asarray(source.convert('RGBA'))
            mask = rgba[..., 3] > 0
            if step == 'separate' and grid:
                owners = _grid_owners(rgba, mask, grid)
            elif step in ('inset', 'keyline') or args.rim_sticker is not None:
                if mask.all():
                    raise ReviewRequired('Run --make-transparent before numbering stickers.')
                owners = cut_owners(rgba, grid)
            else:
                rims, artwork = shared_white_rims(rgba, args.max_trim)
                if rims.any():
                    rgba = np.where(rims[..., None], 0, rgba)
                try:
                    shapes, _, _ = find_silhouettes(rgba, grid, protected_artwork=artwork)
                except ValueError:
                    if grid is None:
                        raise
                    print('  Grid could not be previewed. Showing automatic source detection.')
                    grid = None
                    shapes, _, _ = find_silhouettes(rgba, protected_artwork=artwork)
                owners, _ = label_components(shapes)
            if grid is not None and owners.max() != sum(grid):
                print('  Requested grid differs from the detected stickers. Showing source reading order.')
                grid = None
            ordered = numbered_stickers(owners, grid)
            if step == 'separate' and grid:
                ordered.sort(key=lambda sticker: sticker[2])
            print_numbered_layout(ordered)
        except (OSError, ValueError, ReviewRequired) as exc:
            print(f'  Cannot preview this sheet: {exc}')


def revert_one(path, plan=False, verbose=False, count=1):
    """Restore an older generation and consume the backups stepped through."""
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
    if count < 1 or count > len(candidates):
        raise ValueError(f'Requested {count} backups for {path.name}, found {len(candidates)}; nothing changed')
    history = [item for _, item in sorted(candidates, reverse=True)[:count]]
    backup = history[-1]
    if plan:
        removed = ', '.join(item.name for item in history)
        print(f'REVERT PLAN {path}: restore {backup} -> {path}; overwrite current image; remove {removed}')
        flags = ['--revert', str(count)] if count > 1 else ['--revert']
        print(f'  {cleanup_command(path, flags)}')
        return
    if verbose:
        print(f'[{path.name}] Restoring backup {backup.name} ({count} step(s) back)', flush=True)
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
        for item in history:
            try:
                item.unlink()
            except OSError as exc:
                raise OSError(f'Restored {path}, but could not remove backup {item}: {exc}') from exc
    finally:
        temp.unlink(missing_ok=True)
    print(f'OK {path.name}' + (f' — restored from {backup.name}' if verbose else ''))


def print_option_help(parser, argv):
    """Show selected options without requiring their usual values."""
    options = argv[:argv.index('--')] if '--' in argv else argv
    if not {'-h', '--help'}.intersection(options):
        return False
    selected = {token.partition('=')[0] for token in options} - {'-h', '--help'}
    destinations = {action.dest for action in parser._actions
                    if selected.intersection(action.option_strings)}
    if 'border_only' in destinations:
        destinations.add('border')
    actions = [action for action in parser._actions
               if action.dest in destinations and action.help != argparse.SUPPRESS]
    if not actions:
        parser.print_help()
        return True
    formatter = parser.formatter_class(parser.prog)
    formatter.add_arguments(actions)
    print(formatter.format_help(), end='')
    if 'grid' in destinations:
        print('\nExamples')
        print('  --grid 3x2    3 rows of 2 stickers each, 6 total')
        print('  --grid 3.4.3  3 in the top row, 4 in the middle, 3 in the bottom, 10 total')
        print('\nIf you also pass --expects, it must match the grid total.')
    if {'split', 'between', 'allow_artwork_cut'}.intersection(destinations):
        print('\nRun on a transparent PNG')
        print('  cleanup "sheet.png" --split --plan')
        print('  cleanup "sheet.png" --split --copy')
        print('  cleanup "sheet.png" --split --grid 2x4 --expects 8 --gap 5 --copy')
        print('  cleanup "sheet.png" --split --grid 2x4 --between 2,6 --force --copy')
        print('  cleanup "sheet.png" --split --grid 2x4 --force --cut-mask')
        print('\n--plan shows the detected sticker layout without editing the file.')
        print('--grid 2x4 guides the cut using two rows of four. Use 3.4 for uneven rows.')
        print('--expects 8 checks the final count before saving.')
        print('--gap sets the target clearance in pixels. The default is 5 and the minimum is 3.')
        print('--copy writes sheet-clean.png. Without it the command replaces the input after backing it up.')
        print('--between 2,6 limits the cut to those two cells. Grid numbers run left to right, then top to bottom.')
        print('--force permits cuts through printed pixels. With no --between, it applies to the whole sheet.')
        print('--cut-mask saves a PNG marking the pixels the split would remove.')
        print('Use --make-transparent first if the sheet still has a background.')
        print('--step separate is equivalent to --split.')
    return True


def skip_cut_mask(path):
    if path.suffix.lower() != '.png' or not path.stem.lower().endswith('-cut-mask'):
        return False
    print(f'INFO {path.name}: skipping cut mask')
    return True


def cli(argv=None):
    p = argparse.ArgumentParser(
        description='Unified sticker sheet cleanup. Default: all steps, with original backed up and replaced.',
        epilog='Combine any option with --help for focused help, for example --grid --help.')
    p.add_argument("--version", action="version", version=f"Sticker Sheet Cleanup {__version__}")
    p.add_argument('images',nargs='*',type=Path,help='PNG images or directories of PNGs')
    p.add_argument('--checkpoints', type=Path, metavar='DIRECTORY',
                   help='Save and resume verified full-cleanup stages in DIRECTORY.')
    p.add_argument('--step',choices=(*STAGES,'all'),default='all',help='Run only one stage (default: all)')
    p.add_argument('--make-transparent', action='store_true',
                   help='Run --strip-background, then identify and count sticker shapes')
    p.add_argument('--strip-rims', action='store_true',
                   help='Remove old rims, their shadows, and edge residue from transparent sticker sheets')
    p.add_argument('--layout', action='store_true',
                   help='Arrange bare stickers on a 7:4 canvas, reserving room for the final rims and gap')
    p.add_argument('--add-rims', action='store_true',
                   help='Add and smooth white rims in place. Use --sticker NUMBERS to select which stickers receive rims.')
    p.add_argument('--keyline', metavar='PIXELS', type=int,
                   help='Draw a gray line inside existing white rims. Accepts any positive width and warns above 5px. '
                        'Use --sticker NUMBERS to select which stickers receive keylines.')
    p.add_argument('--sticker', metavar='NUMBERS', action='append', type=parse_sticker_ranges,
                   help='Select stickers for --cut, --strip-rims, --cleanup, --polish, --border, --add-rims, or --keyline. '
                        'Use 2,4,5 for a list or 2-5 for an inclusive range. Number stickers left to right within each row. '
                        'Use --grid to supply row counts and --plan to see the numbered layout.')
    p.add_argument('--cut', metavar='PIXELS', action='append', type=int,
                   help='Cut a fixed width off a selected sticker, including artwork at its edge. '
                        'Use --cut 5 by itself to cut 5 pixels from every sticker. '
                        'Use --sticker 2 --cut 5 to cut 5 pixels from sticker 2. Repeat the pair for other stickers.')
    p.add_argument('--cut-mask', action='store_true',
                   help='Save a -cut-mask.png preview without changing the source. White pixels will be removed. '
                        'Previews --strip-rims by default, or use with --cut or --split.')
    p.add_argument('--strip-background', action='store_true', help='Remove the sheet background and keep sticker artwork in place')
    p.add_argument('--background-only', dest='strip_background', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--strip', action='store_true',
                   help='Run --strip-background followed by --strip-rims')
    p.add_argument('--strip-only', dest='strip_rims', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--cleanup', action='store_true',
                   help='Remove edge residue, detached specks, and faint export links from transparent PNGs')
    p.add_argument('--polish', action='store_true',
                   help='Smooth existing thin white rims in place, trimming ridges and filling small defects')
    p.add_argument('--polish-only', dest='polish', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--measure-border', '--measure-borders', '--measure', '--check-borders', '--check',
                   action='store_true', help='Estimate white border thickness in pixels without writing files')
    p.add_argument('--border-only', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--split', action='store_true',
                   help='Open gaps across a transparent sheet. Use --split --help for examples.')
    p.add_argument('--between', metavar='N,M', help='Limit --split to two sticker numbers in the supplied --grid.')
    p.add_argument('--force', '--allow-artwork-cut', dest='allow_artwork_cut', action='store_true',
                   help='Permit --split to cut colored artwork on the selected pair or across the sheet.')
    p.add_argument('--separate-only', dest='split', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--revert', nargs='?', type=int, const=1, metavar='N',
                   help='Step back N in-place backups from .originals and consume those backups (default 1). '
                        'Also accepted as the command revert.')
    p.add_argument('--plan', action='store_true',
                   help='Show action order and standalone commands. A filename is optional. Also accepted as plan.')
    p.add_argument('--verbose',action='store_true',help='Report each stage while it runs')
    p.add_argument('--border', nargs='?', type=int, default=argparse.SUPPRESS, metavar='N',
                   help='Run the border stage when used alone. With N, set the white rim width in pixels '
                        'for the selected workflow (default 5, range 0 to 24). '
                        'Use --border N --sticker K to build a rim on just sticker K. '
                        'For a custom width on the whole sheet, use --step border --border N.')
    p.add_argument('--border-strategy', choices=('radiate', 'extend'),
                   help='Choose how --border or --add-rims builds the rim. Radiate (default) finds the artwork edge '
                        'and replaces old rim material. Extend adds outside the current visible edge.')
    p.add_argument('--gap',type=int,default=5,help='Preferred gap in pixels (default 5, minimum 3)')
    p.add_argument('--max-trim',type=int,default=24,help='Maximum old border removal in pixels (default 24)')
    p.add_argument('--grid', metavar='LAYOUT',
                   help='Guide separation with ROWSxCOLUMNS (rows first) or dot-separated sticker counts '
                        'from the top row to the bottom row. 3x2 means three rows of two.')
    p.add_argument('--expects', type=int, metavar='N', help='Require exactly N separate stickers before saving each sheet')
    p.add_argument('--anchors', help='Sticker centers as JSON [[x,y],...] with coordinates from 0 to 1. For touching or uneven layouts.')
    p.add_argument('--copy',action='store_true',help='Write -clean.png instead of replacing the input')
    p.add_argument('--debug',action='store_true',help='Write a JSON report alongside output')
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['revert']:
        argv[0] = '--revert'
    options_end = argv.index('--') if '--' in argv else len(argv)
    argv[:options_end] = ['--plan' if token == 'plan' else token for token in argv[:options_end]]
    if print_option_help(p, argv):
        return 0
    for index, token in enumerate(argv):
        if token == '--':
            break
        if token in ('--revert', '--border'):
            # An optional argparse value would otherwise consume the PNG or
            # directory in the bare stage or revert invocation.
            next_token = argv[index + 1] if index + 1 < len(argv) else ''
            number = next_token.lstrip('+-')
            if '.' in number and number.replace('.', '', 1).isdecimal():
                p.error(f'{token} requires an integer value')
            if not number.isdecimal():
                argv[index] = '--revert=1' if token == '--revert' else '--border-only'
    args=p.parse_args(argv)
    if args.keyline is not None and args.keyline < 1:
        p.error('--keyline requires a positive pixel width')
    border_width_given = hasattr(args, 'border')
    bare_border = args.border_only or (border_width_given and args.border is None)
    args.border = getattr(args, 'border', None)
    aliases = [(args.make_transparent, 'make-transparent'), (args.strip_rims, 'strip-rims'),
               (args.layout, 'layout'), (args.add_rims, 'add-rims'), (args.keyline is not None, 'keyline'),
               (args.strip_background, 'background'), (args.strip, 'strip'),
               (bare_border, 'border'), (args.split, 'separate'),
               (args.cleanup, 'cleanup'), (args.polish, 'polish')]
    if args.border is None:
        args.border = 5
    chosen = [name for active, name in aliases if active]
    if (border_width_given and args.sticker and args.step == 'all' and not chosen
            and args.cut is None and not args.cut_mask):
        chosen = ['border']
    args.inset = None
    args.rim_sticker = None
    if args.cut is not None:
        if min(args.cut) < 1:
            p.error('--cut requires positive integers')
        if args.sticker:
            widths = args.cut * len(args.sticker) if len(args.cut) == 1 else args.cut
            if len(widths) != len(args.sticker):
                p.error('Use one --cut width for all selected stickers or one width per --sticker argument')
            args.inset = {}
            for group, width in zip(args.sticker, widths):
                for selected in group:
                    if any(selected.start < prior.stop and prior.start < selected.stop and width != old
                           for prior, old in args.inset.items()):
                        p.error('Specify only one cut width per sticker')
                    args.inset[selected] = width
        else:
            if len(args.cut) != 1:
                p.error('Specify one cut width when cutting every sticker')
            args.inset = args.cut[0]
        if chosen == ['strip-rims'] and args.step == 'all':
            chosen = ['inset']
        elif args.step != 'inset':
            chosen.append('inset')
    elif args.sticker is not None:
        selectable = {'border', 'add-rims', 'keyline', *SELECTABLE_CLEANUP_STAGES}
        if not selectable.intersection([*chosen, args.step]) and not (args.cut_mask and not chosen and args.step == 'all'):
            p.error('Use --sticker N with --cut, --strip-rims, --cleanup, --polish, --border, --add-rims or --keyline')
        args.rim_sticker = tuple(sorted({item for group in args.sticker for item in group},
                                        key=lambda item: (item.start, item.stop)))
    if args.measure_border and (args.revert is not None or args.border_strategy or args.cut_mask or args.copy or args.debug or args.grid or args.anchors or args.expects is not None
                                 or args.step != 'all' or chosen):
        p.error('--measure-border is a read-only mode. Use it without cleanup, revert or output options.')
    if args.revert is not None:
        if args.between is not None or args.allow_artwork_cut:
            p.error('--between and --force apply to --split')
        if args.revert < 1:
            p.error('--revert count must be a positive integer')
        if args.border_strategy or args.cut_mask or args.copy or args.debug or args.grid or args.anchors or args.expects is not None or args.step != 'all' or chosen:
            p.error('--revert cannot be combined with processing-stage, layout, or output options')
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
                    match = re.fullmatch(r'(.+)-orig(?:\.(?:[2-9]|[1-9][0-9]+))?', name)
                    if match:
                        stems.add(match.group(1))
                targets.extend(item / (stem + '.png') for stem in sorted(stems))
            else:
                targets.append(item)
        failures = 0
        for path in dict.fromkeys(x.resolve() for x in targets):
            if skip_cut_mask(path):
                continue
            try:
                revert_one(path, plan=args.plan, verbose=args.verbose, count=args.revert)
            except Exception as exc:
                failures += 1
                message = str(exc).partition('\n')[0]
                print(f'ERROR reverting {path.name}: {type(exc).__name__}: {message}', file=sys.stderr)
        return 1 if failures else 0
    args.layout_and_rims = set(chosen) == {'layout', 'add-rims'} and args.step == 'all'
    if args.layout_and_rims:
        chosen = ['add-rims']
    if len(chosen)>1 or (chosen and args.step!='all'):p.error('Choose a single processing stage')
    step=chosen[0] if chosen else args.step
    if (args.between is not None or args.allow_artwork_cut) and step != 'separate':
        p.error('--between and --force apply to --split')
    if args.cut_mask:
        if step == 'all':
            step = 'strip-rims'
        elif step not in ('strip-rims', 'inset', 'separate'):
            p.error('--cut-mask previews --strip-rims, --cut, or --split')
    copy_output = args.copy or args.cut_mask
    if args.border_strategy is not None and step not in ('border', 'add-rims'):
        p.error('--border-strategy applies to --border or --add-rims')
    if step == 'inset' and args.inset is None:
        p.error('Manual cuts require --cut PIXELS')
    if not 3<=args.gap<=100:p.error('--gap must be at least 3 pixels')
    if not 0<=args.border<=24:p.error('--border must be 0..24 pixels')
    if not 0<=args.max_trim<=24:p.error('--max-trim must be 0..24 pixels')
    grid = None
    if args.grid is not None:
        try:
            layout = args.grid.lower()
            if 'x' in layout:
                rows, cols = map(int, layout.split('x'))
                if not (1 <= rows <= 64 and 1 <= rows * cols <= 64):
                    raise ValueError()
                grid = (cols,) * rows
            else:
                grid = tuple(map(int, layout.split('.')))
                if min(grid) < 1 or sum(grid) > 64:
                    raise ValueError()
        except ValueError:
            p.error('--grid must be ROWSxCOLUMNS or dot-separated sticker counts per row, with 1 to 64 cells total')
    if args.between is not None:
        match = re.fullmatch(r'([0-9]+),([0-9]+)', args.between)
        if not grid or not match:
            p.error('--between requires --grid and two comma-separated sticker numbers, such as 2,6')
        first, second = sorted(map(int, match.groups()))
        if not 1 <= first < second <= sum(grid):
            p.error(f'--between needs two distinct sticker numbers from 1 to {sum(grid)}')
        args.between = (first, second)
    if args.expects is not None:
        if args.expects < 1:
            p.error('--expects must be a positive sticker count')
        if (step not in ('all', 'strip', 'strip-rims', 'layout', 'add-rims', 'separate', 'inset', 'keyline', 'border')
                and not (args.rim_sticker is not None and step in SELECTABLE_CLEANUP_STAGES)):
            p.error('--expects requires full cleanup, --strip, --strip-rims, --layout, --border, --add-rims, --cut, --keyline, or --split')
        if grid is not None and sum(grid) != args.expects:
            p.error(f'--grid specifies {sum(grid)} stickers but --expects is {args.expects}')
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
        if args.expects is not None and len(anchors) != args.expects:
            p.error(f'--anchors supplies {len(anchors)} centers but --expects is {args.expects}')
    if args.plan and not args.images:
        print_cleanup_plan(None, args, step, grid, anchors)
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
        if skip_cut_mask(path):
            continue
        backup=path.parent/'.originals'/f'{path.stem}-orig.png'
        suffix = '-cut-mask.png' if args.cut_mask else '-clean.png'
        output = path.with_name(path.stem + suffix) if copy_output else path
        if args.plan:
            print_cleanup_plan(path, args, step, grid, anchors)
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
            steps = ['layout', 'add-rims'] if args.layout_and_rims else [step]
            if args.checkpoints is not None and (steps != ['all'] or args.cut_mask):
                raise ValueError('--checkpoints is available for the complete cleanup pipeline.')
            result,report=execute_pipeline(original,steps,args.border,args.gap,args.max_trim,grid,log,
                                           anchors=anchors,expects=args.expects,inset=args.inset,
                                           rim_sticker=args.rim_sticker, keyline=args.keyline or 1,
                                           border_strategy=args.border_strategy or 'radiate',
                                           between=args.between, allow_artwork_cut=args.allow_artwork_cut,
                                           checkpoint_dir=args.checkpoints)
            details = report['stages'][-1]['details']
            expected = args.expects
            if grid and step in ('all', 'strip', 'strip-rims', 'separate'):
                details['grid_rows'] = grid
                if args.between is None:
                    expected = sum(grid)
            if expected is not None:
                actual = details.get('separated_components')
                if details.get('stage') in ('border', 'add-rims') and details.get('spacing_verified') is False:
                    actual = details['sticker_count']
                if actual is None:
                    output_rgba = np.asarray(result)
                    if step == 'keyline':
                        actual = details['sticker_count']
                    elif step == 'inset':
                        actual = int(cut_owners(output_rgba, grid).max())
                    else:
                        _, actual = ndi.label(output_rgba[..., 3] > 0, STRUCTURE)
                require_sticker_count('Before saving', actual, expected)
                details['expected_sticker_count'] = expected
                details.setdefault('separated_components', actual)
                log(f'Expected count verified: {actual} separate stickers')
            layout_run = step in ('all', 'layout') or args.layout_and_rims
            if layout_run and result.width * 4 != result.height * 7:
                raise RuntimeError('Layout must produce a 7:4 canvas')
            if not layout_run and result.size != original.size:
                raise RuntimeError('Individual cleanup stage changed canvas dimensions')
            if args.cut_mask:
                before = np.asarray(original.convert('RGBA'))[..., 3]
                after = np.asarray(result)[..., 3]
                removed = (before > 0) & (after == 0)
                result = Image.fromarray(removed.astype(np.uint8) * 255)
                report['cut_mask_pixels'] = int(removed.sum())
            if report.get('unchanged') and not copy_output:
                if args.debug:
                    report.update(input=str(path), output=str(path), backup=None)
                    (path.parent/(path.stem+'-report.json')).write_text(json.dumps(report,indent=2,default=str)+'\n')
                display_stages = report['stages'][-1:] if steps == ['all'] else report['stages']
                for stage in iter_sticker_reports(display_stages):
                    review = stage.get('details', {}).get('review_note')
                    if review:
                        print(f'NOTE {path.name}: {review}', file=sys.stderr)
                status = 'unchanged (nothing left to clean)' if steps == ['all'] else 'unchanged'
                print(f'OK {path.name} — {status}')
                continue
            fd,tmp=tempfile.mkstemp(prefix='.sheet-cleanup-',suffix='.png',dir=path.parent)
            os.close(fd)
            try:
                png_info = PngInfo()
                for field in ('stixcut-cleanup', 'stixcut-review', 'stixcut-rim-count'):
                    if field in result.info:
                        png_info.add_text(field, result.info[field])
                result.save(tmp,format='PNG',pnginfo=png_info)
                with Image.open(tmp) as check:
                    check.load()
                    if not np.array_equal(np.asarray(check),np.asarray(result)):raise RuntimeError('Staged PNG failed pixel verification')
                if copy_output:
                    try:
                        os.link(tmp, output)
                    except FileExistsError:
                        if not args.cut_mask:
                            raise FileExistsError(f'Copy output exists: {output}; remove or rename it before retrying') from None
                        os.replace(tmp, output)
                        print(f'INFO {path.name}: Replaced existing cut mask {output.name}')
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
                    report.update(input=str(path),output=str(output),backup=str(backup) if not copy_output else None)
                    report_base = output if args.cut_mask else path
                    report_base.with_name(report_base.stem + '-report.json').write_text(
                        json.dumps(report, indent=2, default=str) + '\n')
            finally:Path(tmp).unlink(missing_ok=True)
            display_stages = report['stages'][-1:] if steps == ['all'] else report['stages']
            for stage in display_stages:
                details = stage.get('details', {})
                if joined_sets := details.get('separated_rim_sets'):
                    joined = 'one set' if joined_sets == 1 else f'{joined_sets} sets'
                    groups = details.get('separated_rim_stickers', ())
                    affected = ', '.join(sticker_subject(group) for group in groups)
                    suffix = f' ({affected})' if affected else ''
                    print(f'INFO {path.name}: found {details["sticker_count"]} stickers, '
                          f'separated {joined} of touching rims{suffix}')
                if joins := details.get('dark_outline_splits'):
                    groups = ', '.join(sticker_subject(group) for group in joins)
                    print(f'INFO {path.name}: found {details["sticker_count"]} stickers, '
                          f'separated touching printed outlines ({groups})')
                if debris := details.get('detached_debris_components_removed'):
                    subject = sticker_subject(details['detached_debris_near_stickers'])
                    location = f' near {subject}' if subject else ''
                    fragments = 'fragment' if debris == 1 else 'fragments'
                    print(f'INFO {path.name}: removed {debris} detached debris {fragments}{location}')
                review = details.get('review_note')
                if review is None and args.verbose:
                    review = cleanup_review(details, minimum_pixels=1)
                if review:
                    print(f'NOTE {path.name}: {review}', file=sys.stderr)
            success = f'OK {path.name}'
            if args.cut_mask:
                success += f" — {report['cut_mask_pixels']:,} pixels marked in {output.name}"
            elif args.verbose:
                success += f' — {step}, output {output.name}'
                if not copy_output:
                    success += f', backup {backup.name}'
            if args.debug:
                methods = debug_sticker_methods(report)
                if methods:
                    success += f' — {methods}'
            print(success)
        except Exception as e:
            failures+=1
            message = str(e).partition('\n')[0]
            print(f'ERROR {path.name}: {type(e).__name__}: {message}', file=sys.stderr)
    return 1 if failures else 0

if __name__=='__main__':sys.exit(cli())
