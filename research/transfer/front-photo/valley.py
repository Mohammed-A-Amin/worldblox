"""Survey-aligned research elevation from a nearly frontal, individually attributed photograph."""
import argparse
from hashlib import sha1
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def runs(mask):
    indices=np.flatnonzero(mask)
    return [g for g in np.split(indices,np.where(np.diff(indices)>1)[0]+1) if len(g)]


def measure(photo,prefix):
    if sha1(photo.read_bytes()).hexdigest()!='df211d3d676da4c16f5316ba2c82a45a9cc8e215':
        raise ValueError("Photo differs from the pinned version")
    im=Image.open(photo).convert('L').resize((882,700),Image.Resampling.LANCZOS)
    pixels=np.asarray(im)
    # Row search intervals and corresponding landmarks were identified on this photo.
    openings=[]
    for label,y0,y1 in (('upper',202,255),('lower',300,513)):
        mask=pixels[y0:y1]<100
        for xx in runs(mask.mean(axis=0)>.65):
            x0,x1=int(xx[0]),int(xx[-1]+1)
            if x0<50 or x1>878 or not 20<x1-x0<66:continue
            if label=='lower' and 300<x0<510:continue  # entrance awnings overlap these bays
            yy=max(runs(mask[:,x0+4:x1-4].mean(axis=1)>.65),key=len)
            openings.append(dict(row=label,pixels=[x0,int(y0+yy[0]),x1,int(y0+yy[-1]+1)]))
    # Bright horizontal edges recur across separate bays; reflections seldom agree
    # at the same elevation in most bays. Emit a bar only with local support too.
    lower=[r for r in openings if r['row']=='lower']
    edges=[]
    for r in lower:
        x,y,X,Y=r['pixels']
        line=np.median(pixels[y:Y,x+5:X-5],axis=1)
        indices=find_peaks(line-gaussian_filter1d(line,3),prominence=5,distance=5)[0]
        edges.append(y+indices[(indices>6)&(indices<len(line)-6)])
    for r,rows in zip(lower,edges,strict=True):
        r['repeated_edge_rows']=[int(y) for y in rows if sum(np.any(abs(other-y)<=2) for other in edges)>=5]
    data=np.load(f'{prefix}-0-19.npz')
    s,z,n=(data[k] for k in ('st','z','side'))
    door=(np.array([418.2288637037951,400.26674721207536])-data['a'])@data['d']
    crest=(abs(z-96.75)<.16)&(n>1.15)&(abs(s-door)<16)
    bins=np.arange(door-16,door+16,.1)
    count=np.histogram(s[crest],bins)[0]
    peaks=find_peaks(gaussian_filter1d(count.astype(float),1.7),prominence=1.5,distance=10)[0]
    xpeaks=bins[peaks]+.05
    diffs=np.diff(xpeaks)
    pitch=float(np.median(diffs[(diffs>1.7)&(diffs<2.6)]))
    centers=np.array([(v['pixels'][0]+v['pixels'][2])/2 for v in openings if v['row']=='upper'])
    x_scale=2*pitch/np.median(np.diff(centers))
    landing=(abs(s-door)<2)&(n>3)&(n<4)&(z<77)
    low=float(np.median(z[landing]));high=float(np.median(z[crest]))
    y_scale=(high-low)/(551-137)
    # Three shallow canopies align the horizontal origin independently of the mapped door.
    canopy_pixels=np.array([344.,430.,512.])
    groups=[(47.5,50.5),(52.,55.),(56.,59.)]
    def canopy_centers(samples):
        st,dep,elev=(samples[k] for k in ('st','side','z'))
        return np.array([np.median(st[(st>a)&(st<b)&(dep>2.4)&(dep<5)&
                                      (elev>78.65)&(elev<79.25)]) for a,b in groups])
    center=float(np.median(canopy_centers(data)-(canopy_pixels-430)*x_scale))
    for r in openings:
        x0,y0,x1,y1=r['pixels']
        r['rail_elevations_m']=[low+(551-y)*y_scale for y in r.get('repeated_edge_rows',[])]
        r['station_m']=[center+(x-430)*x_scale for x in (x0,x1)]
        r['elevation_m']=[low+(551-y)*y_scale for y in (y1,y0)]
    # Visible jambs and transom heads in the three central bays (manually traced).
    entries=[]
    for left,right,head in [(324,372,307),(406,456,307),(489,537,307)]:
        entries.append(dict(station_m=[center+(x-430)*x_scale for x in (left,right)],
                            head_m=low+(551-head)*y_scale,threshold_m=low))
    older=np.load(f'{prefix}-1-19.npz')
    st,dep,elev=[older[k] for k in ('st','side','z')]
    canopy=elev[(abs(st-door)<2)&(dep>2)&(dep<4)&(elev>77)&(elev<82)]
    return dict(feature='r94099',wall=19,photo_sha1=sha1(photo.read_bytes()).hexdigest(),pixel_size=[882,700],
                orientation='north forecourt; positive screen x points west along the wall',
                canopy_center_pixels=canopy_pixels.tolist(),canopy_center_station_m=center, older_canopy_horizontal_residuals_m=(canopy_centers(older)-(center+(canopy_pixels-430)*x_scale)).tolist(),
                measured_crest_pitch_m=pitch,crest_stations_m=xpeaks.tolist(),
                x_m_per_pixel=x_scale,y_m_per_pixel=y_scale,threshold_primary_m=low,
                canopy_prediction_m=low+(551-466)*y_scale,older_canopy_m=float(np.median(canopy)),
                older_canopy_returns=len(canopy),openings=openings,entries=entries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('photo','prefix','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(measure(a.photo,a.prefix),indent=2)+'\n')
