"""Locate coherent curb rises in cross-sections normal to a mapped roadway."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import median_filter
from shapely.geometry import LineString
from worldblox.grid import Grid
from worldblox.mapdata import load_map

def profiles():
    _,sc,_=load_map(Grid(),Path('.cache/osm'))
    roads=[f for f in sc.features if f.tags.get('name')=='Hearst Avenue' and f.tags.get('highway')=='tertiary']
    junction=np.array([602.0035571062169,35.06302075398372])
    local=[f for f in roads if f.centerline.distance(__import__('shapely').Point(junction))<.1]
    d=np.load('build/north-gate-street/road-returns.npz')['points']
    out=[]
    for f in local:
        line=f.centerline
        anchor=line.project(__import__('shapely').Point(junction))
        for station in np.arange(2,line.length-1,1.):
            c=np.array(line.interpolate(station).coords[0])
            if np.linalg.norm(c-junction)>44:continue
            u=c-line.interpolate(station-.5).coords[0];u/=np.linalg.norm(u)
            if u[0]<0:u=-u
            n=np.array([-u[1],u[0]])
            xy=d[:,:2]-c
            along=xy@u;across=xy@n
            for sign in [-1,1]:
                centers=np.arange(.1,13.1,.2)
                use=(abs(along)<.6)&(across*sign>0)&(across*sign<13)
                ids=np.floor(across[use]*sign/.2).astype(int)
                heights=d[use,2]
                z=np.array([np.median(heights[ids==i]) if (ids==i).sum()>=3 else np.nan for i in range(len(centers))])
                candidates=[]
                for i in range(18,len(z)-4):
                    before=z[i-3:i];after=z[i:i+3]
                    if not np.isfinite(np.r_[before,after]).all():continue
                    jump=np.median(after)-np.median(before)
                    jitter=np.ptp(before)+np.ptp(after)
                    if .07<jump<.26 and jitter<.14:
                        candidates.append((float(jump-jitter*.6),float(centers[i]-.1),float(jump)))
                out.append(dict(way=f.id,along=float((c-junction)@u),center=c.tolist(),normal=(sign*n).tolist(),side=sign,candidates=sorted(candidates,reverse=True)[:3]))
    return out
if __name__=='__main__':
    print(json.dumps(profiles(),indent=2))
