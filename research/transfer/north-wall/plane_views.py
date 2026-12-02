"""Fit facade-to-facade image transforms on siding and check separate window landmarks."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path('build/north-gate-street')
frames={r['id']:r for file in ['retrieval','neighbors'] for r in json.loads((ROOT/(file+'.json')).read_bytes())}
def load(key):
    p=Path('.cache/north-wall/northwest.jpg') if key=='2009' else Path('.cache/kartaview-facades')/(frames[key]['sha1']+'.jpg')
    return cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)

def detect(im,mask=None):
    contrast=cv2.createCLAHE(clipLimit=2).apply(im)
    return cv2.SIFT_create(contrastThreshold=.012).detectAndCompute(contrast,mask)

def pairs(src,dst):
    matcher=cv2.BFMatcher()
    def good(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2) if m.distance<.78*n.distance}
    rev=good(dst,src)
    return [(a,b) for a,b in good(src,dst).items() if rev.get(b)==a]

def project(h,xy):
    return cv2.perspectiveTransform(np.array(xy,dtype=np.float64).reshape(-1,1,2),h)[:,0]

def run():
    src=load('332129043')
    # Tall studio bay, measured in crop coords plus the stored crop origin.
    poly=np.array([[201,246],[362,95],[379,258],[217,418]])+[2240,220]
    # Lower shingled wall is the fit region. Keep the glazing exclusive to testing.
    wall=np.array([[218,426],[380,270],[426,495],[207,659]])+[2240,220]
    mask=np.zeros_like(src)
    for path in [poly,wall]:cv2.fillPoly(mask,[path.astype('int32')],255)
    kp,ds=detect(src,mask)
    records=[]
    for key in ['332129041','332129045','2009']:
        im=load(key);target=np.zeros_like(im)
        if key=='2009':target[:int(im.shape[0]*.76),:int(im.shape[1]*.55)]=255
        else:target[:int(im.shape[0]*.87),int(im.shape[1]*.62):]=255
        kt,dt=detect(im,target)
        matches=pairs(ds,dt)
        a=np.array([kp[i].pt for i,j in matches]);b=np.array([kt[j].pt for i,j in matches])
        select=np.array([cv2.pointPolygonTest(wall.astype('float32'),tuple(v),False)>=0 for v in a],dtype=bool)
        rec=dict(target=key,fit_matches=int(select.sum()),window_matches=int((~select).sum()))
        if select.sum()>=4:
            h,ok=cv2.findHomography(a[select],b[select],cv2.USAC_MAGSAC,3.)
            if h is not None:
                rec['siding_inliers']=int(ok.sum())
                res=np.linalg.norm(project(h,a)-b,axis=1)
                held=(~select)&(res<5.)
                rec['held_window_within_5px']=int(held.sum())
                rec['held_window_median_all_px']=float(np.median(res[~select])) if (~select).any() else None
                rec['held_window_spread_px']=np.ptp(a[held],axis=0).tolist() if held.any() else []
                rec['corners']=project(h,poly).tolist()
                rec['H']=h.tolist()
        records.append(rec)
    return records
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
