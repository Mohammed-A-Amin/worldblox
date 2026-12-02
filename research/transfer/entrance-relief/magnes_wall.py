"""Test planar transfer of window outlines across two street photographs using unused image ties."""
import json
from pathlib import Path
import cv2
import numpy as np

root=Path('build/magnes-drive')
# Coarse facade-only masks, drawn in the displayed half-resolution crop frame.
regions=[[(0,15),(162,1),(571,342),(561,433),(294,425),(0,333)],
         [(133,54),(305,156),(449,235),(423,449),(65,329),(92,181)]]
ids=['513464625','513464705']
keys=[]; descriptors=[]; images=[]
sift=cv2.SIFT_create()
for n,region in zip(ids,regions):
    im=cv2.imread(str(root/'images'/(n+'.jpg')))[:1000,:1500]
    mask=np.zeros(im.shape[:2],'uint8')
    cv2.fillPoly(mask,[2*np.array(region,'int32')],255)
    kp,desc=sift.detectAndCompute(im,mask)
    keys.append(np.array([k.pt for k in kp],dtype=float))
    descriptors.append(desc)
    images.append(im)
pairs=cv2.BFMatcher().knnMatch(descriptors[1],descriptors[0],k=2)
good=[a for a,b in pairs if a.distance<.72*b.distance]
src=np.array([keys[1][a.queryIdx] for a in good]);dst=np.array([keys[0][a.trainIdx] for a in good])
# Reserve spatial cells in the source view. Deduplicate orientations at the same site.
_,keep=np.unique(src.round(),axis=0,return_index=True)
src,dst=src[keep],dst[keep]
hold=(np.floor(src[:,0]/70)+np.floor(src[:,1]/70))%3==0
H,inliers=cv2.findHomography(src[~hold],dst[~hold],cv2.RANSAC,3)
def project(q):return cv2.perspectiveTransform(np.array(q,dtype='float64').reshape(-1,1,2),H)[:,0]
e=np.linalg.norm(project(src[hold])-dst[hold],axis=1)
# Visible opening in 513464705; outer corners are approximate due to shadow and the sign.
quad=2*np.array([[174,78],[306,177],[292,293],[151,215]])
for im,q in zip(images,[project(quad),quad]):
    cv2.polylines(im,[q.round().astype('int32')],True,(0,230,255),4)
cv2.imwrite(str(root/'window-transfer.jpg'),np.hstack([cv2.resize(i,(600,400)) for i in images]))
print(json.dumps(dict(training=len(src)-int(hold.sum()),training_inliers=int(inliers.sum()),held=len(e),
                      held_within_4px=int((e<=4).sum()),held_median_px=float(np.median(e)),
                      estimated_corners_625_px=project(quad).tolist()),indent=2))
