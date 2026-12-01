#!/usr/bin/env python3
"""Verify count, alpha clearance, and original deep-interior preservation."""
import sys,glob,os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
root=sys.argv[1] if len(sys.argv)>1 else '/mnt/data/regression023-final'
failed=0
for p in sorted(glob.glob(root+'/*-clean.png')):
 name=os.path.basename(p).replace('-clean.png','.png')
 src=np.asarray(Image.open(os.path.join(root,name)).convert('RGBA'))
 out=np.asarray(Image.open(p).convert('RGBA'))
 m=out[...,3]>128
 lab,n=ndi.label(m,np.ones((3,3),bool)); counts=np.bincount(lab.ravel());ids=[i for i in range(1,n+1) if counts[i]>1800]
 expected=7 if 'ribbons purple' in name else 8 if 'psych' in name else 5
 gapok=all(not (ndi.binary_dilation(lab==i,iterations=5,structure=np.ones((3,3),bool))&(m&(lab!=i))).any() for i in ids)
 deep=ndi.binary_erosion(src[...,3]>128,iterations=5,structure=np.ones((3,3),bool))
 retained=int((deep & (out[...,3]<128)).sum())
 ok=len(ids)==expected and gapok and (retained==0 if 'psych' not in name else retained<25000)
 failed+=not ok
 print(('PASS' if ok else 'FAIL'),name,'components',len(ids),'expected',expected,'gap',gapok,'deep_source_removed',retained)
print('failed',failed)
sys.exit(bool(failed))
