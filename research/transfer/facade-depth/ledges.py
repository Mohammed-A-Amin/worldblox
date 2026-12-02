"""Recover repeating horizontal projections from long, level strips of survey returns."""
import numpy as np
import trimesh
from scipy.signal import find_peaks
from shapely.geometry import Polygon
from worldblox.experiment import mesh_heights


def ledges(shell,data):
    st,z,n,src=(data[k] for k in ("st","z","side","src"))
    low,high=shell.bounds[:,2]
    bins=np.arange(low+2,high-3,.1)
    hist,_=np.histogram(z,bins)
    peaks,_=find_peaks(hist,prominence=40,distance=7)
    candidates=[]
    length=np.linalg.norm(data["a"]-data["b"])
    for i in peaks:
        height=bins[i]+.05
        band=abs(z-height)<.15
        xs=[]; depths=[]
        for x in np.arange(2,length-2,2):
            take=band&(abs(st-x)<1)
            v=n[take]
            if len(v)>=7 and np.unique(src[take]).size>=2 and np.ptp(v)>.15:
                xs.append(x); depths.append(np.quantile(v,.9))
        if len(xs)<8 or np.ptp(xs)<.55*length:
            continue
        xs=np.array(xs)
        slope,b=np.polyfit(xs,depths,1)
        if np.quantile(abs(np.array(depths)-(slope*xs+b)),.8)>.20:
            continue
        candidates.append((float(np.median(z[band])),xs,slope,b))
    solids=[];rows=[]
    levels=np.array([v[0] for v in candidates])
    approved=set()
    for middle in levels:
        for bottom in levels[levels<middle-2.5]:
            spacing=middle-bottom
            if spacing>9:continue
            top=np.flatnonzero(abs(levels-middle-spacing)<.22)
            if len(top):approved.update([bottom,middle,levels[top[0]]])
    for height,x,slope,b in candidates:
        if height not in approved:continue
        for run in np.split(x,np.flatnonzero(np.diff(x)>4)+1):
            if len(run)<4:continue
            stations=np.arange(run[0],run[-1]+.1,.5)
            base=mesh_heights(shell,np.column_stack((stations,np.full_like(stations,height))))
            outer=slope*stations+b
            ok=np.flatnonzero(np.isfinite(base)&(outer>base+.12)&(outer<base+1.6))
            for ix in np.split(ok,np.flatnonzero(np.diff(ok)>1)+1):
                if len(ix)<8:continue
                xy=np.column_stack((stations[ix],outer[ix]))
                inner=np.column_stack((stations[ix],base[ix]-.06))
                polygon=Polygon(np.vstack([xy,inner[::-1]])).simplify(.025)
                prism=trimesh.creation.extrude_polygon(polygon,height=.12)
                prism.apply_translation([0,0,height-.12])
                solids.append(prism)
                rows.append(dict(elevation_m=height,station_span_m=stations[ix[[0,-1]]].tolist(),
                                 projected_area_m2=polygon.area,thickness_prior_m=.12))
    return solids,rows
