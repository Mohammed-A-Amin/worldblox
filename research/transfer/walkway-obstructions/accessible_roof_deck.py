"""Test whether a mapped outdoor upper-level path belongs on a low roof deck."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

from covered_route_portals import FLIGHTS, route
from returns_fit import extract
from two_portal_passage import package_shell
from worldblox.experiment import mesh_heights


def deck_samples(grid, footprint, flight, level):
    pts = extract(grid, footprint.buffer(-.2), flight, classes=(0,1,2,3,4,5,6,8))
    last = pts[pts[:,3] == pts[:,4]]
    near = last[np.abs(last[:,2]-level)<.40]
    if len(near)<6:
        raise ValueError('Too few deck observations')
    cells, group = np.unique(np.floor(near[:,:2]), axis=0, return_inverse=True)
    order=np.argsort(group)
    rows=np.split(near[order], np.flatnonzero(np.diff(group[order]))+1)
    patches=[np.median(row[:,:3],axis=0) for row in rows if len(row)>=3 and np.ptp(row[:,2])<.30]
    upper=last[last[:,2]>level+2]
    return np.array(patches), upper


def build(base, out, record, reference, feature):
    r=json.loads(record.read_bytes())
    level=np.mean(json.loads(reference.read_bytes())['endpoint_m'])
    grid, _, footprint=route(r['way'],feature)
    train,_=deck_samples(grid, footprint, FLIGHTS[0], level)
    held,upper=deck_samples(grid, footprint, FLIGHTS[1], level)
    center=np.mean(train[:,:2],axis=0)
    def design(xy):
        return np.column_stack((xy-center,np.ones(len(xy))))
    plane=np.linalg.lstsq(design(train[:,:2]),train[:,2],rcond=None)[0]
    x,y=np.meshgrid(*[np.arange(a+.25,b,.5) for a,b in zip(footprint.bounds[:2],footprint.bounds[2:])])
    xy=np.column_stack((x.ravel(),y.ravel()))
    xy=xy[shapely.contains_xy(footprint,*xy.T)]
    coverage=float(np.mean(cKDTree(train[:,:2]).query(xy)[0]<2.0))
    if coverage<.7 or np.linalg.norm(plane[:2])>.08:
        raise ValueError(f'Inadequate deck support: {coverage:.3f}, plane {plane}')
    info=dict(training_cells=len(train),coverage_within_2m=coverage,plane=plane.tolist(),center=center.tolist())
    def reconstruct(mesh):
        # All coordinates are in the projected east/up/south frame. Clip the
        # original solid from above, preserving its footprint and lower levels.
        lo,hi=mesh.bounds
        cutter=trimesh.creation.box(hi-lo+[4,4,4])
        cutter.apply_translation((lo+hi)/2)
        v=cutter.vertices.copy()
        lid=v[:,1]>v[:,1].mean()
        v[lid,1]=design(v[lid][:,[0,2]])@plane
        cutter.vertices=v
        changed=trimesh.boolean.intersection([mesh,cutter],engine='manifold')
        if not changed.is_volume:
            raise ValueError('Deck cut failed to preserve solid')
        for name,m in [('before',mesh),('after',changed)]:
            predicted=mesh_heights(m,held[:,:2])
            err=abs(held[:,2]-predicted)
            up=mesh_heights(m,upper[:,:2]) if len(upper) else []
            info[name]=dict(held_cells=len(err),within_25cm=int(np.sum(err<.25)),mae_m=float(np.nanmean(err)),
                            high_returns=len(upper),high_within_25cm=int(np.sum(abs(upper[:,2]-up)<.25)))
        return changed
    receipt=package_shell(base,out,feature,'surveyed_roof_deck',info,reconstruct)
    return dict(package=receipt,fit=info)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','out','record','reference'):
        parser.add_argument(name,type=Path)
    parser.add_argument('feature')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))
