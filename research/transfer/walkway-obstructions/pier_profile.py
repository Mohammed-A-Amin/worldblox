"""Estimate repeated pier side faces, spacing and front plane for a terrace frontage."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from returns_fit import extract
from worldblox.grid import Grid
from terrace_apertures import geometry
from terrace_rays import FLIGHTS


def frame(a,b,center):
    u=(b-a)/np.linalg.norm(b-a)
    v=u[::-1]*[-1,1]
    return u,v*np.sign((a-center)@v)


def fit(points,length,prior=None):
    s,d,h=points[:,:3].T
    # Thin station peaks across several depths identify vertical side faces.
    ok=(s>2)&(s<length-2)&(d>.85)&(d<2.8)&(h>1.05)&(h<2.5)
    bins=np.arange(0,length+.04,.04)
    profile=gaussian_filter1d(np.histogram(s[ok],bins)[0].astype(float),1.)
    ix,_=find_peaks(profile,distance=7,prominence=.42)
    peaks=(bins[ix]+bins[ix+1])/2
    if len(peaks)<4:return None
    # Search for two repeating parallel faces, giving each observed station one vote.
    best=None
    pitches=np.arange(4.,8.01,.02) if prior is None else np.arange(prior[0]-.08,prior[0]+.081,.02)
    widths=np.arange(.36,1.01,.04) if prior is None else np.arange(prior[1]-.10,prior[1]+.101,.04)
    for pitch in pitches:
        for right in peaks:
            err=(peaks-right+pitch/2)%pitch-pitch/2
            active=abs(err)<.11
            for width in widths:
                other=abs(err+width)<.11
                if min(active.sum(),other.sum())<2:continue
                # Count distinct repeats so a compound facade at one spot cannot dominate.
                score=np.sum(np.maximum(0,1-abs(err)/.11))+np.sum(np.maximum(0,1-abs(err+width)/.11))
                if best is None or score>best[0]:best=(score,pitch,right,width)
    if best is None:return None
    _,pitch,right,width=best
    phase=(s-right+pitch/2)%pitch-pitch/2
    mask=(phase>-.95*width)&(phase<-.05*width)&(h>1.05)&(d>2)&(d<4.5)
    if mask.sum()<6:return None
    depth_edges=np.arange(2.,4.52,.04)
    hist=np.histogram(d[mask],depth_edges)[0]
    k=np.argmax(gaussian_filter1d(hist.astype(float),1.3))
    d0=depth_edges[k]+.02
    face=mask&(abs(d-d0)<.12)
    sites=[]
    for station in np.arange(right-pitch*np.ceil(right/pitch),length,pitch):
        in_site=abs(s-station+width/2)<width/2+.13
        side_points=ok&in_site&((abs(phase)<.13)|(abs(phase+width)<.13))
        cap=face&in_site
        if side_points.sum()<3 or cap.sum()<4:continue
        if np.ptp(h[side_points])<.45 or np.ptp(d[side_points])<.35:continue
        sites.append(dict(station_m=float(station),front_m=float(np.median(d[cap])),side_points=int(side_points.sum()),
                          front_points=int(cap.sum()),observed_inner_m=float(np.min(d[side_points]))))
    return dict(pitch_m=float(pitch),right_phase_m=float(right%pitch),width_m=float(width),face_depth_m=float(np.median(d[face])),sites=sites)


def run(shared=False):
    _,_,host,line,level=geometry();corners=np.array(line.simplify(.2).coords);center=np.array(line.centroid.coords[0])
    cloud=extract(Grid(),line.buffer(7),FLIGHTS[0],classes=(0,1,2,3,4,5,6,8),point_source_ids=True)
    p=cloud[(cloud[:,2]>level+.45)&(cloud[:,2]<level+2.5)]
    result=[]
    first_pass=json.loads(Path(__file__).with_name('evans-pier-fit.json').read_bytes()) if shared else []
    for side,(a,b) in enumerate(zip(corners,corners[1:])):
        u,v=frame(a,b,center)
        local=np.column_stack(((p[:,:2]-a)@u,(p[:,:2]-a)@v,p[:,2]-level,p[:,5]))
        subset=local[(local[:,1]>.5)&(local[:,1]<4.5)&(local[:,0]>0)&(local[:,0]<np.linalg.norm(b-a))]
        refs=[r['model'] for r in first_pass if r['side']!=side and len(r['model']['sites'])>=3]
        prior=None
        if len(refs)>=2 and np.ptp([r['pitch_m'] for r in refs])<.12 and np.ptp([r['width_m'] for r in refs])<.12:
            prior=np.median([[r['pitch_m'],r['width_m']] for r in refs],axis=0)
        model=fit(subset,np.linalg.norm(b-a),prior)
        if model is None:continue
        folds={}
        for strip in np.unique(subset[:,3]):
            held=subset[subset[:,3]==strip]
            trained=fit(subset[subset[:,3]!=strip],np.linalg.norm(b-a),prior)
            if trained:
                # Distance of held body points to the closest of the three modeled vertical faces.
                errors=[]
                for site in trained['sites']:
                    x=held[:,0]-site['station_m'];d=held[:,1];w=trained['width_m'];front=site['front_m']
                    mask=(x>=-w-.18)&(x<=.18)&(d>=site['observed_inner_m'])&(d<=front+.18)
                    ds=np.minimum.reduce([abs(x),abs(x+w),abs(d-front)])
                    errors.extend(ds[mask].tolist())
                folds[int(strip)]=dict(width_m=trained['width_m'],pitch_m=trained['pitch_m'],sites=len(trained['sites']),
                                       held_points=len(errors),median_distance_m=float(np.median(errors)) if errors else None)
            else:folds[int(strip)]=None
        result.append(dict(side=side,model=model,folds=folds,shared_prior=prior.tolist() if prior is not None else None))
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--shared',action='store_true')
    print(json.dumps(run(p.parse_args().shared),indent=2))
