"""Final alpha topology/clearance enforcement. Never deletes interior holes."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
S=np.ones((3,3),bool)
def verify_and_clearance(image,expected,gap=5,max_shave=3):
 a=np.asarray(image.convert('RGBA')).copy(); m=a[...,3]>128
 lab,n=ndi.label(m,S);sizes=np.bincount(lab.ravel());ids=[i for i in range(1,n+1) if sizes[i]>1800]
 if len(ids)!=expected:raise ValueError(f'Final alpha contains {len(ids)} substantial silhouettes, expected {expected}')
 if int(m.sum()-sum(sizes[ids]))>300:raise ValueError('Detached artwork remains in output; refusing to discard it')
 masks=[lab==i for i in ids]
 def collisions(parts):
  union=np.logical_or.reduce(parts)
  return [bool((ndi.binary_dilation(x,iterations=gap,structure=S)&(union&~x)).any()) for x in parts]
 for k in range(max_shave+1):
  bad=collisions(masks)
  if not any(bad):break
  if k==max_shave:raise ValueError(f'Cannot guarantee {gap}px clearance without >{max_shave}px perimeter trimming')
  masks=[ndi.binary_erosion(x,iterations=1,structure=S) if b else x for x,b in zip(masks,bad)]
 keep=np.logical_or.reduce(masks)
 removed=m&~keep
 if removed.sum()>m.sum()*.04:raise ValueError('Excessive perimeter trimming required')
 a[removed]=0
 return Image.fromarray(a),{'final_components':len(ids),'final_gap_px':gap,'final_perimeter_trimmed_px':int(removed.sum())}

def rebuild_border(image, expected, border=5, gap=5):
    a=np.asarray(image.convert('RGBA')).copy()
    m=a[...,3]>96
    lab,n=ndi.label(m,S); sizes=np.bincount(lab.ravel())
    ids=[i for i in range(1,n+1) if sizes[i]>1800]
    if len(ids)!=expected: raise ValueError('Border stage component count mismatch')
    # Normalize inward: avoids expanding into neighboring stickers, removes fringe.
    out=np.zeros_like(a); changed=0
    for i in ids:
        mask=ndi.binary_fill_holes(lab==i)
        core=ndi.binary_erosion(mask,structure=S,iterations=border) if border else mask
        ring=mask&~core
        out[core]=a[core]; out[ring]=255
        changed+=int((ring & (np.min(a[...,:3],axis=2)<245)).sum())
    result,details=verify_and_clearance(Image.fromarray(out),expected,gap=gap)
    b=np.asarray(result); labels,n=ndi.label(b[...,3]>0,S)
    for i in range(1,n+1):
        mask=ndi.binary_fill_holes(labels==i)
        ring=mask&~ndi.binary_erosion(mask,structure=S,iterations=border) if border else np.zeros_like(mask)
        if not np.all(b[ring]==255): raise ValueError('Final white border coverage failed')
    details.update(border_px=border, replaced_nonwhite_edge_pixels=changed)
    return result,details
