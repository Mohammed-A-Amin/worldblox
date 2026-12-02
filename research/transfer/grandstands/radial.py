"""Recover a repeatable arc from evenly sampled exterior outline positions."""
import numpy as np


def arc(poly):
    ring=poly.exterior
    xy=np.array([ring.interpolate(d).coords[0] for d in np.arange(0,ring.length,.65)])
    rng=np.random.default_rng(180)
    best=None
    for _ in range(700):
        a,b,c=xy[rng.choice(len(xy),3,replace=False)]
        dif=np.array([b-a,c-a])
        if abs(np.linalg.det(dif))<2:continue
        center=a+np.linalg.solve(2*dif,(dif**2).sum(axis=1))
        radius=np.linalg.norm(a-center)
        if not 8<radius<100:continue
        dist=np.linalg.norm(xy-center,axis=1)
        inliers=abs(dist-radius)<.45
        angle=np.sort(np.arctan2(*(xy[inliers]-center).T[::-1]))
        span=2*np.pi-np.diff(np.r_[angle,angle[0]+2*np.pi]).max()
        if span<1.6 or inliers.mean()<.22:continue
        score=inliers.sum()
        if best is None or score>best[0]:best=(score,center,radius,inliers)
    if best is None:return None
    _,center,radius,mask=best
    offsets=xy[mask]-center
    sol=np.linalg.lstsq(np.column_stack((2*offsets,np.ones(len(offsets)))),np.sum(offsets**2,axis=1),rcond=None)[0]
    center=center+sol[:2]
    return center,float(np.median(np.linalg.norm(xy[mask]-center,axis=1)))
