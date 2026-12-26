"""Number source sticker outlines consistently in diagnostics and previews."""

import numpy as np
from scipy import ndimage as ndi


class ReviewRequired(ValueError):
    """The image cannot be processed confidently with the selected settings."""


def numbered_stickers(owners, grid=None):
    """Number separated components left to right within each row."""
    return number_sticker_boxes(ndi.find_objects(owners), grid)


def number_sticker_boxes(bounds, grid=None):
    boxes = list(enumerate(bounds, 1))
    boxes.sort(key=lambda item: (item[1][0].start + item[1][0].stop, item[1][1].start))
    rows = []
    if grid is not None:
        if sum(grid) != len(boxes):
            raise ReviewRequired(f'--grid specifies {sum(grid)} stickers, found {len(boxes)} separate stickers.')
        start = 0
        for count in grid:
            rows.append(boxes[start:start + count])
            start += count
    else:
        for item in boxes:
            y = item[1][0]
            if rows:
                top = np.median([box[0].start for _, box in rows[-1]])
                bottom = np.median([box[0].stop for _, box in rows[-1]])
                overlap = min(y.stop, bottom) - max(y.start, top)
                if overlap >= .5 * min(y.stop - y.start, bottom - top):
                    rows[-1].append(item)
                    continue
            rows.append([item])

    numbered = []
    for row, items in enumerate(rows, 1):
        items.sort(key=lambda item: item[1][1].start + item[1][1].stop)
        for column, (label, box) in enumerate(items, 1):
            numbered.append((row, column, label, box))
    return numbered


def number_rim_groups(groups, numbers):
    return sorted({tuple(sorted(numbers[label] for label in group)) for group in groups
                   if all(label in numbers for label in group)})


def numbered_seam_groups(owners, seam, width, grid=None):
    """Identify the finished sticker outlines on either side of each cut."""
    if not seam.any():
        return []
    numbers = {label: number for number, (_, _, label, _) in enumerate(numbered_stickers(owners, grid), 1)}
    cuts, _ = ndi.label(seam, np.ones((3, 3), dtype=bool))
    groups = set()
    for index, (y, x) in enumerate(ndi.find_objects(cuts), 1):
        box = np.s_[max(0, y.start - width):y.stop + width, max(0, x.start - width):x.stop + width]
        local = owners[box]
        cut = cuts[box] == index
        distances = []
        for label in np.unique(local):
            if label:
                distance = ndi.distance_transform_edt(local != label)[cut].min()
                if distance <= width:
                    distances.append((distance, numbers[label]))
        if len(distances) >= 2:
            groups.add(tuple(sorted(number for _, number in sorted(distances)[:2])))
    return sorted(groups)


def sticker_subject(numbers):
    ids = list(map(str, sorted(set(numbers))))
    if len(ids) == 1:
        return f'sticker {ids[0]}'
    if ids:
        return 'stickers ' + ', '.join(ids[:-1]) + ' and ' + ids[-1]
    return ''
