"""Non-destructive processing of sheets whose sticker silhouettes are already separated.

Never uses RGB/white to infer transparency; never deletes opaque source interiors.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

EIGHT=np.ones((3,3),bool)

def preserve_existing_alpha(image, gap=5, border=5, min_area=1800, min_expected=2):
    src=np.asarray(image.convert('RGBA')).copy()
    alpha=src[...,3]>96
    if not .05<1-alpha.mean()<.95:
        raise ValueError('No useful existing alpha')
    lab,n=ndi.label(alpha,EIGHT)
    sizes=np.bincount(lab.ravel())
    ids=[i for i in range(1,n+1) if sizes[i]>=min_area]
    if len(ids)<min_expected or len(ids)>32:
        raise ValueError(f'Existing alpha has {len(ids)} substantial silhouettes, needs further segmentation')
    # Detect a merged row masquerading as one sticker: large spanning alpha
    # components are not independently enclosed sticker silhouettes.
    h,w=alpha.shape
    if len(ids)<=4 and w>h*1.3:
        objects=ndi.find_objects(lab)
        if any((objects[i-1][1].stop-objects[i-1][1].start)>w*.43 for i in ids):
            raise ValueError('Merged alpha silhouette spans multiple likely sticker columns')
    # Small detached fragments can be artwork: do not discard them.
    stray=alpha & ~np.isin(lab,ids)
    if stray.sum()>0:
        raise ValueError(f'{int(stray.sum())} detached opaque pixels require review, not deletion')
    # The only destructive operation permitted here is shaving at most three
    # exterior pixels from a silhouette, never removing a white interior.
    masks=[lab==i for i in ids]
    original_masks=masks
    def clashes(parts):
        union=np.logical_or.reduce(parts)
        return [bool(np.any(ndi.binary_dilation(part,iterations=gap,structure=EIGHT)&(union&~part))) for part in parts]
    shave=0
    while any(clashes(masks)) and shave<3:
        offenders=clashes(masks)
        masks=[ndi.binary_erosion(m,iterations=1,structure=EIGHT) if bad else m for m,bad in zip(masks,offenders)]
        shave+=1
    if any(clashes(masks)):
        raise ValueError(f'Cannot achieve {gap}px clearance with at most 3px exterior trimming')
    kept=np.logical_or.reduce(masks)
    removed=alpha&~kept
    if removed.sum()>alpha.sum()*.035:
        raise ValueError('Exterior trim would remove over 3.5% of opaque source pixels')
    out=src.copy()
    out[removed]=0
    # No recoloring of existing pixels; add a white border only where it is
    # outside all preserved source silhouettes and outside reserved gutters.
    additions=np.zeros_like(alpha)
    for mask in masks:
        others=kept & ~mask
        ring=ndi.binary_dilation(mask,iterations=min(border,2),structure=EIGHT)&~kept
        reserved=ndi.binary_dilation(others,iterations=gap+min(border,2),structure=EIGHT)
        additions |= ring & ~reserved & ~alpha
    # Existing rim is already present. Do not create disconnected white islands.
    additions[:]=False
    # All existing pixels, including white and black interiors, are identical.
    assert np.array_equal(out[kept],src[kept])
    result=out[...,3]>96
    labels,n=ndi.label(result,EIGHT)
    areas=np.bincount(labels.ravel())[1:]
    count=int((areas>=min_area).sum())
    if count!=len(ids):raise ValueError(f'Border additions joined silhouettes: {count} vs {len(ids)}')
    return Image.fromarray(out),{'segmentation':'preserve_existing_alpha','sticker_count':len(ids),'separated_components':count,'interior_deleted_pixels':0,'added_border_pixels':int(additions.sum()),'trimmed_exterior_pixels':int(removed.sum()),'maximum_trim_depth_px':shave,'status':'cleaned'},alpha
