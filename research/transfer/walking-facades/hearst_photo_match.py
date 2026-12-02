"""Measure whether the owner's exterior close-up can be registered to drive-by images."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from worldblox.export import write_json


def describe(path):
    gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    scale=min(1,1600/max(gray.shape))
    gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    key,desc=cv2.SIFT_create(nfeatures=6500).detectAndCompute(gray,None)
    return (np.asarray([k.pt for k in key],np.float32),desc,gray.shape)


def fit(first,second):
    a,da,shape=first;b,db,_=second
    matcher=cv2.BFMatcher()
    def pairs(query,train):
        return {(k.queryIdx,k.trainIdx) for k,n in matcher.knnMatch(query,train,k=2) if k.distance<.77*n.distance}
    matches=sorted(pairs(da,db)&{(j,i) for i,j in pairs(db,da)})
    if len(matches)<4:return dict(matches=len(matches),inliers=0)
    x,y=zip(*matches);src=a[list(x)];dst=b[list(y)]
    H,mask=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,3,maxIters=5000,confidence=.999)
    if H is None:return dict(matches=len(matches),inliers=0)
    support=src[mask.ravel()==1]
    area=cv2.contourArea(cv2.convexHull(support)) if len(support)>=3 else 0
    return dict(matches=len(matches),inliers=len(support),source_support_fraction=area/np.prod(shape))


def main(folder):
    cv2.setNumThreads(2);cv2.setRNGSeed(42)
    shots=json.loads((folder/"street-frames.json").read_bytes())
    owner=describe(folder/"front.jpg")
    images={s["id"]:describe(Path(".cache/kartaview-facades")/(s["sha1"]+".jpg")) for s in shots if "sha1" in s}
    owner_pairs={k:fit(owner,v) for k,v in images.items()}
    controls={}
    for a,b in [("332133637","332133635"),("332128941","332128939"),("521243597","521243605")]:
        controls[a+"-"+b]=fit(images[a],images[b])
    write_json(folder/"owner-photo-match.json",dict(owner_to_street=owner_pairs,street_controls=controls))
    print(owner_pairs,controls)

if __name__=="__main__":main(Path(sys.argv[1]))
