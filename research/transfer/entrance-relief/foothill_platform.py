"""Recover the connected measured upper terrace adjoining a suspected roof-edge patch."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from part_roof_heights import FLIGHTS,Grid,extract,load_map
from pulse_roof_surface import fit_surface


def main():
    d=Path('build/foothill-platform-data');d.mkdir(exist_ok=True)
    grid=Grid();features,_,_=load_map(grid,Path('.cache/osm'))
    raw=np.load('build/projection-covered-data/w24907719-patch-1.npz');v,f=raw['vertices'],raw['faces']
    patch=shapely.union_all(shapely.polygons(v[f,:2]))
    seed=float(np.median(v[:,2]));region=patch.buffer(22).intersection(grid.polygon)
    cache=[]
    for fl in FLIGHTS:
        file=d/(fl+'.npz')
        if not file.exists():np.savez_compressed(file,points=extract(grid,region,fl,classes=tuple(range(32)),point_source_ids=True))
        cache.append(np.load(file)['points'])
    p=cache[0]
    band=p[(p[:,3]==1)&(abs(p[:,2]-seed)<.30)]
    xy,plane,foot=fit_surface(band)
    buildings=shapely.union_all([p for _,p,_ in features if p.intersects(region)])
    candidates=shapely.get_parts(foot.difference(buildings))
    g=max(candidates,key=lambda s:s.intersection(patch).area)
    new=g.simplify(.10,preserve_topology=True).intersection(region).difference(buildings)
    # Do not overwrite the original texture or warp unobserved terrain.
    (d/'upper.wkb').write_bytes(new.wkb)
    ref=cache[1][shapely.contains_xy(new,*cache[1][:,:2].T)]
    z=(ref[:,:2]-xy)@plane[:2]+plane[2]
    return dict(origin=xy.tolist(),plane=plane.tolist(),area_m2=new.area,overlap_seed_m2=new.intersection(patch).area,
                seed_m2=patch.area,search_boundary_m=new.boundary.intersection(region.boundary.buffer(.25)).length,
                held=len(ref),held_upper_hits=int((abs(ref[:,2]-z)<.25).sum()),held_lower=int((ref[:,2]<z-2).sum()))


if __name__=='__main__':print(json.dumps(main(),indent=2))
