"""Screen every exported mapped doorway using strip-held tests and the actual pedestrian mesh."""
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Point
from doorway_returns import HERE,extract,measurements
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

def run():
    base=Path('build/berkeley-low-paving-cli')
    m=json.loads((base/'manifest.json').read_bytes());origin=np.array(m['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    grid=Grid(m['bounds_wsen']);_,s,_=load_map(grid,Path('.cache/osm'))
    doors={d.node:d for group in s.entrances.values() for d in group}
    rows=json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows']
    region=shapely.union_all([Point(doors[r['node']].origin).buffer(3) for r in rows])
    shapely.prepare(region)
    cloud=extract(grid,region,'CA_AlamedaCo_3_2021',classes=(0,1,2,6),point_source_ids=True)
    tree=cKDTree(cloud[:,:2])
    paved=[]
    for n in scene.graph.nodes_geometry:
        if n.rsplit('_',2)[-2] not in ('asphalt','brick','concrete','gravel','pavers','wood'):continue
        t,k=scene.graph[n];off=origin+t[:3,3];mesh=scene.geometry[k]
        paved.append((mesh,off,(mesh.bounds+off)[:,[0,2]]))
    results=[]
    for row in rows:
        d=doors[row['node']]
        points=cloud[tree.query_ball_point(d.origin,3)]
        delta=points[:,:2]-d.origin;x=delta@d.axis;z=delta@d.normal
        keep=(points[:,3]==points[:,4])&(abs(points[:,2]-row['threshold'])<.65)&(abs(x)<=d.width/2+.25)&(z>=.05)&(z<=1.55)
        points=points[keep];x=x[keep];z=z[keep]
        top=np.full(len(points),np.nan)
        for mesh,off,bounds in paved:
            if (bounds[0]>d.origin+3).any() or (bounds[1]<d.origin-3).any():continue
            top=np.fmax(top,mesh_heights(mesh,points[:,:2]-off[[0,2]])+off[1])
        trials=[]
        for strip in np.unique(points[:,5]):
            fit=measurements(d,points,np.flatnonzero(points[:,5]!=strip))
            test=(points[:,5]==strip)&np.isfinite(top)
            if 'sill_m' in fit and test.sum()>=5:
                pred=fit['sill_m']+x[test]*fit['side_slope']+(z[test]-.08)*fit['out_slope']
                trials.append(dict(strip=int(strip),sites=int(test.sum()),original_mae_m=float(abs(top[test]-points[test,2]).mean()),
                                   candidate_mae_m=float(abs(pred-points[test,2]).mean())))
        results.append(dict(node=d.node,name=row['name'],returns=len(points),strips=len(np.unique(points[:,5])),tests=trials))
    return results

if __name__=='__main__':print(json.dumps(run(),indent=2))
