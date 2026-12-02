"""Measure facade support in wall coordinates, excluding artificial AOI clip edges."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from part_roof_heights import FLIGHTS, Grid, extract, load_map
from worldblox.terrain import TerrainFaces


def main():
    grid=Grid()
    base=Path('build/greenhouse-surveyed-ridges')
    tile=next(grid.tiles())
    ground=TerrainFaces(tile.polygon.bounds,np.load(base/'terrain/r00_c00.npy'))
    rows=[]
    for fid,poly,tags in load_map(grid,Path('.cache/osm'))[0]:
        if tags.get('building')!='greenhouse':
            continue
        clouds=[]
        for flight in FLIGHTS:
            file=base/(fid+'-'+flight+'-wall.npz')
            if not file.exists():
                np.savez_compressed(file,points=extract(grid,poly.boundary.buffer(3).intersection(grid.polygon),flight,classes=tuple(range(32)),point_source_ids=True,intensity=True))
            clouds.append(np.load(file)['points'])
        coords=np.array(poly.exterior.coords)
        for i,(a,b) in enumerate(zip(coords,coords[1:])):
            edge=shapely.LineString([a,b]).intersection(tile.polygon)
            if edge.length<4:
                continue
            a,b=np.asarray(edge.coords)[[0,-1]]
            length=np.linalg.norm(b-a)
            u=(b-a)/length
            n=np.array([-u[1],u[0]])
            sides=[]
            for cloud in clouds:
                st=(cloud[:,:2]-a)@u
                cross=(cloud[:,:2]-a)@n
                h=cloud[:,2]-ground.height(cloud[:,:2])
                keep=(st>.3)&(st<length-.3)&(abs(cross)<1.65)&(h>.7)&(h<(5.7 if fid=='w109187426' else 2.8))
                sides.append(np.column_stack((st[keep],cross[keep],h[keep],cloud[keep,5:])))
            if not len(sides[0]):
                continue
            bins=np.arange(-1.65,1.7,.05)
            counts=np.histogram(sides[0][:,1],bins)[0]
            mode=float(bins[np.argmax(gaussian_filter1d(counts.astype(float),1.5))]+.025)
            evidence=[]
            for side in sides:
                wall=side[abs(side[:,1]-mode)<.22]
                # Adjacent horizontal height bands distinguish vertical traces from a lone ledge.
                stations=np.arange(0,length+.25,.25)
                heights=np.arange(.5,6.26,.25)
                hist=np.histogram2d(wall[:,0],wall[:,2],bins=[stations,heights])[0]
                span=(hist>0).sum(axis=1)
                peaks=find_peaks(span,distance=3,prominence=2,height=4)[0]
                evidence.append(dict(returns=len(wall),band_count_by_station=span.tolist(),
                                     vertical_candidates=(stations[peaks]+.125).tolist(),strips=np.unique(wall[:,3]).tolist()))
            rows.append(dict(id=fid,edge=i,start=a.tolist(),axis=u.tolist(),length=length,offset_m=mode,flights=evidence))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
