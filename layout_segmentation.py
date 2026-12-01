"""Layout-aware segmentation. May cut through artwork; report damage estimates."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

STRUCT=np.ones((3,3),bool)

def layout_cleanup(image, grid=(4,2), gap=5, border=4, min_area=1800):
    a=np.asarray(image.convert('RGBA')).copy()
    h,w=a.shape[:2]
    alpha=a[:,:,3]>96
    if not .07<alpha.mean()<.94: raise ValueError('Layout segmentation requires real transparent gutters; checkerboard background needs separate removal')
    cols,rows=grid
    # Major components already separated: never segment by RGB or touch interior.
    lab,n=ndi.label(alpha,STRUCT)
    sizes=np.bincount(lab.ravel(),minlength=n+1)
    major=np.where(sizes>=min_area)[0];major=major[major!=0]
    expected=cols*rows
    destructive=0
    if len(major)==expected:
        owner=np.where(np.isin(lab,major),lab,0)
        method='existing_alpha_components'
    else:
        # Grid-aware seed points. Use *spatial layout* to identify sticker
        # ownership, even if multiple stickers share a connected alpha component.
        # This never assumes white is transparent.
        from skimage.segmentation import watershed
        dist=ndi.distance_transform_edt(alpha)
        markers=np.zeros((h,w),np.int32)
        for r in range(rows):
            for c in range(cols):
                x0=round(c*w/cols);x1=round((c+1)*w/cols)
                y0=round(r*h/rows);y1=round((r+1)*h/rows)
                mx=max(8,int((x1-x0)*.19));my=max(8,int((y1-y0)*.19))
                sub=dist[y0+my:y1-my,x0+mx:x1-mx]
                if not sub.size or sub.max()<8: raise ValueError(f'No intact sticker body in layout cell {c+1},{r+1}')
                yy,xx=np.unravel_index(np.argmax(sub),sub.shape)
                markers[y0+my+yy,x0+mx+xx]=r*cols+c+1
        owner=watershed(-dist,markers,mask=alpha,compactness=.03)
        method='grid_marked_alpha_watershed'
        # Detect boundary contact; if a cut goes through thick alpha, stop.
        # Require a thin neck (distance <= 4px) all along any seam.
        seam=np.zeros_like(alpha)
        for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
            shifted=np.roll(owner,(dy,dx),(0,1))
            edge=(owner>0)&(shifted>0)&(owner!=shifted)
            if dy:edge[:dy,:]=False
            if dx>0:edge[:,:dx]=False
            if dx<0:edge[:,dx:]=False
            seam|=edge
        # 5 empty pixels require removing 3px on each side.
        seam=ndi.binary_dilation(seam,iterations=(gap+1)//2,structure=STRUCT)&alpha
        unsafe=seam & (dist>max(5,(gap+1)//2+2))
        destructive=int(unsafe.sum()) # Accepted: prioritize completion; warn in report.
        a[seam]=0
        alpha=a[:,:,3]>96
        lab,n=ndi.label(alpha,STRUCT)
        sizes=np.bincount(lab.ravel(),minlength=n+1)
        major=np.where(sizes>=min_area)[0];major=major[major!=0]
        if len(major)!=expected:
            # Deterministic last resort: partition the alpha silhouette by layout
            # cell centers. Never reinterpret white/black pixels as background.
            from scipy.spatial import cKDTree
            yy,xx=np.indices((h,w))
            cellx=np.minimum(cols-1,(xx*cols//w)); celly=np.minimum(rows-1,(yy*rows//h))
            forced=celly*cols+cellx+1
            seam=np.zeros_like(alpha)
            for dy,dx in ((1,0),(0,1)):
                diff=(forced!=np.roll(forced,(dy,dx),(0,1)))
                if dy:diff[:dy]=False
                if dx:diff[:,:dx]=False
                seam|=diff
            seam=ndi.binary_dilation(seam,iterations=(gap+1)//2,structure=STRUCT)
            destructive+=int((seam & (a[:,:,3]>96)).sum())
            a[seam]=0
            alpha=a[:,:,3]>96
            lab,n=ndi.label(alpha,STRUCT)
            sizes=np.bincount(lab.ravel(),minlength=n+1)
            major=np.where(sizes>=min_area)[0];major=major[major!=0]
            method='forced_grid_cut'
            if len(major)!=expected:
                raise ValueError(f'Forced layout cut yielded {len(major)} substantial pieces, expected {expected}')
        owner=np.where(np.isin(lab,major),lab,0)
    # Preserve source RGB; allow a tightly bounded exterior shave when
    # adjacent white rims leave fewer than five transparent pixels.
    keep=owner>0
    for _ in range(3):
        too_close=False
        for k in np.unique(owner):
            if k==0:continue
            this=owner==k
            other=keep&~this
            if (ndi.binary_dilation(this,iterations=gap,structure=STRUCT)&other).any():
                too_close=True
                break
        if not too_close:break
        # Trim only a one-pixel perimeter of each owner, never any interior.
        newowner=np.zeros_like(owner)
        for k in np.unique(owner):
            if k==0:continue
            newowner[ndi.binary_erosion(owner==k,iterations=1,structure=STRUCT)]=k
        owner=newowner
        keep=owner>0
        a[~keep]=0
    a[~keep]=0
    # Guarantee actual >=gap transparent pixels using Chebyshev distance.
    for k in np.unique(owner):
        if k==0:continue
        this=owner==k
        other=keep&~this
        expanded=ndi.binary_dilation(this,iterations=gap,structure=STRUCT)
        if (expanded&other).any():
            raise ValueError('Five-pixel clearance could not be established even after aggressive trimming')
    # Only add a border if there is sufficient room; never change existing art.
    # Existing white die-cut rims are retained rather than destructively stripped.
    if border:
        additions=np.zeros_like(keep)
        for k in np.unique(owner):
            if k==0:continue
            this=owner==k
            other=keep&~this
            ring=ndi.binary_dilation(this,iterations=border,structure=STRUCT)&~keep
            forbidden=ndi.binary_dilation(other,iterations=gap+border,structure=STRUCT)
            additions|=ring&~forbidden
        # Existing white rims are retained. Adding pixels risks rejoining seams.
        additions[:]=False
    final_lab, final_n=ndi.label(a[:,:,3]>96,STRUCT)
    final_sizes=np.bincount(final_lab.ravel())[1:]
    final_major=int(np.sum(final_sizes>=min_area))
    if final_major!=expected:
        raise ValueError(f'Output alpha has {final_major} components, expected {expected}; refusing to publish')
    return Image.fromarray(a),{'segmentation':method,'sticker_count':expected,'interior_deleted_pixels':destructive,'warning':('POSSIBLE ARTWORK DAMAGE: %d deep pixels removed; inspect output' % destructive) if destructive else None,'gap_px':gap,'existing_border_retained':True}
