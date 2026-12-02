"""Measure spatial support for elevated planes independently of the fitted deck."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from covered_route_portals import FLIGHTS, route
from returns_fit import extract, planar_cells


def run(record,reference,feature):
    r=json.loads(record.read_bytes())
    level=np.mean(json.loads(reference.read_bytes())['endpoint_m'])
    grid,_,poly=route(r['way'],feature)
    clouds=[extract(grid,poly.buffer(-.2),flight,classes=(0,1,2,3,4,5,6,8)) for flight in FLIGHTS]
    planes=[planar_cells(p[p[:,2]>level+2]) for p in clouds]
    train,held=planes
    if not len(train):
        return dict(feature=feature,training_cells=0,held_cells=len(held),patches=[])
    # Link neighboring cells only where the two local planes predict compatible elevations.
    distances=cKDTree(train[:,:2]).sparse_distance_matrix(cKDTree(train[:,:2]),1.5,output_type='coo_matrix')
    a,b=distances.row,distances.col
    pred=train[a,2]+np.sum(train[a,3:5]*(train[b,:2]-train[a,:2]),axis=1)
    distances.data=(abs(pred-train[b,2])<.25).astype(float)
    graph=distances.tocsr()
    graph.eliminate_zeros()
    count,groups=connected_components(graph,directed=False)
    patches=[]
    for k in range(count):
        t=train[groups==k]
        if len(t)<2:continue
        if len(held):
            d,idx=cKDTree(t[:,:2]).query(held[:,:2])
            z=t[idx,2]+np.sum(t[idx,3:5]*(held[:,:2]-t[idx,:2]),axis=1)
            matches=held[(d<1.5)&(abs(held[:,2]-z)<.30)]
        else:matches=held
        patches.append(dict(training_cells=len(t),held_cells=len(matches),height_above_deck_m=float(np.median(t[:,2])-level),
                            xy=t[:,:2].tolist(),median_grade=float(np.median(np.linalg.norm(t[:,3:],axis=1)))))
    return dict(feature=feature,training_cells=len(train),held_cells=len(held),patches=patches)


if __name__=='__main__':
    print(json.dumps([run(Path(sys.argv[1]),Path(sys.argv[2]),fid) for fid in sys.argv[3:]],indent=2))
