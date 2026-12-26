"""Verified sticker ownership between segmentation, placement, and rim rendering."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from sticker_numbering import number_sticker_boxes

CONNECTIVITY = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class ArtworkMasks:
    labels: np.ndarray
    boxes: tuple
    numbers: dict

    @classmethod
    def from_alpha(cls, rgba, grid=None):
        labels, _ = ndi.label(rgba[..., 3] > 0, CONNECTIVITY)
        boxes = tuple(ndi.find_objects(labels))
        numbers = {label: number for number, (_, _, label, _) in enumerate(number_sticker_boxes(boxes, grid), 1)}
        return cls(labels, boxes, numbers)

    def pieces(self):
        return [(box, self.labels[box] == label, None)
                for label, box in enumerate(self.boxes, 1)]

    def placed(self, source, result, placements):
        """Translate each mask exactly once and check its retained source RGBA."""
        labels = np.zeros(result.shape[:2], dtype=np.int32)
        for placement in placements:
            label = placement['source_label']
            box = self.boxes[label - 1]
            member = self.labels[box] == label
            x, y = placement['artwork_origin']
            height, width = member.shape
            target = np.s_[y:y + height, x:x + width]
            if not np.array_equal(result[target][member], source[box][member]):
                raise ValueError(f'Placement changed the retained RGBA of sticker {self.numbers[label]}.')
            labels[target][member] = label
        if not np.array_equal(labels > 0, result[..., 3] > 0):
            raise ValueError('Layout contains pixels outside the placed artwork masks.')
        return ArtworkMasks(labels, tuple(ndi.find_objects(labels)), self.numbers)

    def inspect_rims(self, source, result, reach, *, gap):
        """Measure artwork loss, unexpected coverage, rim width, and clearance."""
        artwork = self.labels > 0
        visible = result[..., 3] > 0
        footprint = ndi.binary_fill_holes(artwork, CONNECTIVITY)
        if reach:
            footprint = ndi.binary_dilation(footprint, CONNECTIVITY, iterations=reach)
        rim = visible & ~artwork
        checks = {
            'verified_artwork_pixels': int(artwork.sum()),
            'changed_artwork_pixels': int(np.count_nonzero(np.any(result[artwork] != source[artwork], axis=1))),
            'unowned_exterior_pixels': int(np.count_nonzero(visible & ~footprint)),
            'nonwhite_added_rim_pixels': int(np.count_nonzero(rim & np.any(result[..., :3] != 255, axis=2))),
        }
        if any(checks[key] for key in ('changed_artwork_pixels', 'unowned_exterior_pixels', 'nonwhite_added_rim_pixels')):
            return checks
        # Bound each metric to the relevant neighborhoods, including for
        # sheets whose artwork is sparse on a large canvas.
        boundary = visible & ~ndi.binary_erosion(visible, CONNECTIVITY)
        search = max(24, gap + 1)
        rendered, _ = ndi.label(visible, CONNECTIVITY)
        rendered_boxes = ndi.find_objects(rendered)
        widths = {}
        clearance = None
        closest = None
        render_ids = {}
        for label, box in enumerate(self.boxes, 1):
            y, x = np.argwhere(self.labels[box] == label)[0]
            render_ids[int(rendered[box][y, x])] = label
        for part_id, label in render_ids.items():
            local = expanded_box(rendered_boxes[part_id - 1], visible.shape, search)
            other = visible[local] & (rendered[local] != part_id)
            part = rendered[local] == part_id
            if other.any():
                distance = ndi.distance_transform_cdt(~other, metric='chessboard')
                near = np.where(part, distance, search + 1).min()
                if near <= search and (clearance is None or near - 1 < clearance):
                    clearance = int(near - 1)
                    expanded = ndi.binary_dilation(part, CONNECTIVITY, iterations=int(near))
                    other_ids = np.unique(rendered[local][expanded & other])
                    closest = sorted([self.numbers[label], *(self.numbers[render_ids[int(other_id)]] for other_id in other_ids)])
            if reach:
                silhouette = self.labels[local] == label
                distances = ndi.distance_transform_cdt(~silhouette, metric='chessboard')
                edge = distances[part & boundary[local]]
                widths[self.numbers[label]] = [int(np.percentile(edge, 10)), int(np.percentile(edge, 90))]
        return {**checks, 'rim_width_p10_p90_by_artwork': widths,
            'measured_minimum_gap_px': clearance,
            'gap_measurement_limit_px': search - 1,
            'closest_artwork': closest,
        }


def expanded_box(box, dimensions, reach):
    return tuple(slice(max(0, axis.start - reach), min(limit, axis.stop + reach))
                 for axis, limit in zip(box, dimensions))


def remove_export_haze(rgba, expected=None, *, joins_only=False):
    """Remove unsupported near-transparent pixels without shaving the artwork.

    Keep the original coverage within two pixels of every stronger feature.
    Only narrow that reach at a demonstrated weak join, and accept the cut
    when the independent stronger bodies and recovered alpha agree.
    """
    alpha = rgba[..., 3]
    weak = (alpha > 0) & (alpha <= 12)
    if not weak.any():
        return 0
    strong = alpha > 12
    if not strong.any():
        return 0
    strong_labels, count = ndi.label(strong, CONNECTIVITY)
    sizes = np.bincount(strong_labels.ravel(), minlength=count + 1)[1:]
    body_count = int(np.count_nonzero(sizes >= 36))
    if not body_count:
        return 0
    support = ndi.binary_dilation(strong, CONNECTIVITY, iterations=2)
    remove = weak & ~support
    if (expected is None or expected == count) and count == body_count:
        for reach in (2, 1, 0):
            support = ndi.binary_dilation(strong, CONNECTIVITY, iterations=reach) if reach else strong
            candidate = weak & ~support
            if ndi.label((alpha > 0) & ~candidate, CONNECTIVITY)[1] == count:
                remove = candidate
                break
    if joins_only:
        # Leave detached traces to the rim pass. A join is demonstrated
        # when two substantial bodies share one component in the source.
        source_labels, _ = ndi.label(alpha > 0, CONNECTIVITY)
        bodies = np.flatnonzero(sizes >= 36) + 1
        owner_locations = ndi.maximum(source_labels, strong_labels, bodies)
        if len(np.unique(owner_locations)) == body_count:
            return 0
    rgba[remove] = 0
    return int(remove.sum())
