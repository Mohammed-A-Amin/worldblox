"""Count vertically separated echoes beneath a reconstructed projection in both flights."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from part_roof_heights import Grid,FLIGHTS
from worldblox.terrain import TerrainFaces


def run():
    cache=Path('build/projection-holdout-joins-data')
    base=Path('build/campus-joined-holdout-roofs')
    rows=json.loads(Path('research/transfer/entrance-relief/holdout-join-results.json').read_bytes())
    results=[];tiles={t.key:t for t in Grid().tiles()}
    for r in rows:
        if r['name'] not in ('Foothill Hillside 4','Freeborn Hall'):continue
        geo=np.load(cache/(r['key']+'.npz'));v,f=geo['vertices'],geo['faces']
        outline=shapely.union_all(shapely.polygons(v[f,:2]))
        ground=TerrainFaces(tiles[r['owner']].bounds,np.load(base/'terrain'/(r['owner']+'.npy')))
        rec=dict(name=r['name'],key=r['key']);clouds=[]
        for flight in FLIGHTS:
            p=np.load(cache/(r['id']+'-'+flight+'.npz'))['points']
            p=p[shapely.contains_xy(outline.buffer(.45),*p[:,:2].T)]
            near=cKDTree(v[:,:2]).query(p[:,:2])[1];roof=v[near,2]
            p=p[(p[:,2]>ground.height(p[:,:2])+.5)&(p[:,2]<roof-.5)]
            clouds.append(p)
        primary,held=clouds
        traces=[]
        for i,idx in enumerate(cKDTree(primary[:,:2]).query_ball_point(primary[:,:2],.22)):
            pts=primary[idx]
            if len(np.unique(np.floor(pts[:,2]*4)))>=5 and np.ptp(pts[:,2])>=1.5 and len(np.unique(pts[:,5]))>=2:
                traces.append(i)
        earlier=cKDTree(held[:,:2])
        confirmed=[]
        for i in traces:
            pts=held[earlier.query_ball_point(primary[i,:2],.3)]
            if len(pts)>=2 and np.ptp(pts[:,2])>=1:confirmed.append(i)
        rec.update(below_primary=len(primary),below_held=len(held),primary_vertical_trace_cells=len(np.unique(np.floor(primary[traces,:2]*2),axis=0)),
                   repeated_vertical_trace_cells=len(np.unique(np.floor(primary[confirmed,:2]*2),axis=0)))
        results.append(rec)
    return results


if __name__=='__main__':print(json.dumps(run(),indent=2))
