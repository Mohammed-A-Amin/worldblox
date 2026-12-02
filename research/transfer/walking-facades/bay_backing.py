"""Fit paired facade piers around surveyed balcony guards and the overhang above them."""
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

from package_ledges import face_solid, run


def fit_pier(x, d, mask, guess):
    # Estimate the ordinary wall plane from the wider surroundings. Find the
    # contiguous strip in front of it, separately on each side of each guard.
    cuts=np.arange(guess-.83,guess+.84,.10)
    samples=[]
    for lower,upper in zip(cuts,cuts[1:]):
        values=d[mask&(x>=lower)&(x<upper)]
        samples.append(np.median(values) if len(values)>=2 else np.nan)
    samples=np.array(samples)
    valid=np.isfinite(samples)
    if valid.sum()<6:return None
    wall=np.quantile(samples[valid],.20)
    raised=np.flatnonzero(valid&(samples>wall+.13))
    groups=np.split(raised,np.where(np.diff(raised)>1)[0]+1)
    group=max(groups,key=len)
    if len(group)<3:return None
    start,end=cuts[group[0]],cuts[group[-1]+1]
    depth=np.median(samples[group])
    return [float(start),float(end),float(depth)]


def solve(row,edge,data,pooled=False,panels=False):
    x,d,z,c,f,l=data.T
    clean=(c==6)|((c==1)&(f==1)&(l==1))
    if pooled:
        clean=(c==6)|((c==1)&(f==1))
    balconies=row["features"]
    floor_z=np.median([p["height_m"] for p in balconies])
    near=(x>=0)&(x<edge["length_m"])&(d>.4)&(d<2.8)&clean
    high=near&(z>floor_z+3)
    heights=np.arange(floor_z+3,max(z[high])+.16,.15)
    counts=np.histogram(z[high],heights)[0]
    top=heights[counts.argmax()]+.075
    roof=near&(abs(z-top)<.14)
    # Only bridge adjacent occupied stations; both ends must have outward support.
    grid=np.arange(0,edge["length_m"]+.26,.25)
    hist=np.histogram(x[roof],grid)[0]
    occupied=np.flatnonzero(hist>=5)
    groups=np.split(occupied,np.where(np.diff(occupied)>1)[0]+1)
    run_=max(groups,key=len)
    lo,hi=grid[run_[0]],grid[run_[-1]+1]
    roof&=(x>=lo)&(x<=hi)
    low=near&(z<floor_z-1)
    ground=float(np.quantile(z[low],.10))
    mask=clean&(d>-.35)&(d<.65)&(z>ground+.65)&(z<top-1)
    mask&=(abs(z-floor_z)>.45)&(abs(z-(floor_z+1.15))>.3)
    result=[]
    guards=[p["guard"] for p in balconies]
    centers=np.array([(g["left_m"]+g["right_m"])/2 for g in guards])
    relative=x-centers[np.argmin(abs(x[:,None]-centers),axis=1)]
    template=[fit_pier(relative,d,mask,guess) for guess in (-1.45,1.45)] if pooled else []
    for feature in balconies:
        g=feature["guard"]
        left=fit_pier(x,d,mask,g["left_m"]-.20)
        right=fit_pier(x,d,mask,g["right_m"]+.20)
        if pooled:
            center=(g["left_m"]+g["right_m"])/2
            sides=[left,right]
            for i,prior in enumerate(template):
                if sides[i] is not None or prior is None:continue
                begin,end,depth=prior
                ok=mask&(x>center+begin)&(x<center+end)&(abs(d-depth)<.08)
                if np.count_nonzero(ok)>=8 and len(np.unique(np.floor(z[ok])))>=3:
                    sides[i]=[center+begin,center+end,float(np.median(d[ok]))]
            left,right=sides
        if left and right:
            result.append(dict(left=left,right=right,deck_m=feature["height_m"],ground_m=ground))
    faces=[]
    if panels:
        for left_bay,right_bay in zip(result,result[1:]):
            a,b=left_bay["right"][1],right_bay["left"][0]
            if b-a > np.median(np.diff(centers)):continue
            patch=mask&(x>a+.08)&(x<b-.08)
            depths=[];stations=[]
            for s in np.arange(a+.20,b-.19,.35):
                values=d[patch&(abs(x-s)<.175)]
                if len(values)>=4:
                    stations.append(s);depths.append(np.median(values))
            if len(stations)<4 or stations[-1]-stations[0]<.65*(b-a):continue
            if np.ptp(depths)>.16:continue
            faces.append(dict(start_m=a,end_m=b,depth_m=float(np.median(depths)),ground_m=ground,
                              measured_elevation_range_m=np.quantile(z[patch],[.05,.95]).tolist()))
    return dict(piers=result,intervening_panels=faces, eave=dict(start_m=float(lo),end_m=float(hi),
                height_m=float(np.median(z[roof])),depth_m=float(np.quantile(d[roof],.985))),
                reference="https://dac.berkeley.edu/wayfinding/campus-buildings/anthropology-art-practice")


def build(row,edge):
    model=row["bay_backing"];eave=model["eave"];roof=eave["height_m"];parts=[]
    def add(l,r,b,t,back,front,color):
        parts.extend(face_solid(box(l,b,r,t),back,front,edge,color))
    add(eave["start_m"],eave["end_m"],roof-.18,roof,-.04,eave["depth_m"],[210,201,179])
    for panel in model["intervening_panels"]:
        add(panel["start_m"],panel["end_m"],panel["ground_m"],roof-.16,-.035,panel["depth_m"],[190,181,159])
    for bay in model["piers"]:
        l,r=bay["left"],bay["right"]
        ground,deck=bay["ground_m"],bay["deck_m"]
        for side in (l,r):
            add(side[0],side[1],ground,roof-.16,-.04,side[2],[201,189,165])
        if not model["photo_glazing"]:continue
        # Approximate opening proportions from the eastern exterior reference.
        # The survey constrains the clear span between piers, not each sill.
        bays=[(ground+.32,ground+.62*(deck-ground)),
              (roof-.36*(roof-deck),roof-.33)]
        for sill,head in bays:
            left,right=l[1],r[0]
            add(left,right,sill,head,.002,.026,[83,99,105])
            for s in (left+.03,(left+right)/2,right-.03):
                add(s-.025,s+.025,sill,head,.025,.082,[167,163,148])
            for h in (sill+.035,head-.035,head-.19*(head-sill)):
                add(left,right,h-.03,h+.03,.025,.082,[167,163,148])
            add(left-.025,right+.025,sill-.075,sill,.002,.17,[191,183,165])
    return parts


if __name__=="__main__":
    base=Path("build/campus-repeated-first-echo-rails")
    meta=json.loads((base/"sources.json").read_bytes())["repeated_projections"]["observations"][0]
    root=Path("build/wall-observability");edge=json.loads((root/"edges.json").read_bytes())["features"][meta["edge"]]
    with np.load(root/"primary_lidar.npz") as primary:
        model=solve(meta,edge,primary[meta["edge"]],"--pooled" in sys.argv,"--panels" in sys.argv)
    model["photo_glazing"]="--glazing" in sys.argv
    model["assumptions"]="Pier height extrapolated to roof and ground. Eave thickness, window vertical proportions, finish and sash layout estimated."
    obs=dict(edge=meta["edge"],features=[],bay_backing=model)
    cams=json.loads((base/"cameras.json").read_bytes())
    cams.append(dict(eye=cams[0]["eye"],target=(np.array(cams[0]["target"])+[0,5.2,0]).tolist()))
    run(base,[obs],Path(sys.argv[1]),False,transfer_views=cams,trial_key="bay_backing",additional_geometry=build,
        evidence_metadata=dict(eave_thickness_m=.18, evidence="Primary flight fitted in wall coordinates. Exterior photo informs upper and lower opening proportions."))
