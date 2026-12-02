"""Read the rebuilt paving, door frame, held returns and transition from both campus GLBs."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from shapely.geometry import Point
from doorway_returns import extract, HERE
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

def run(folders,node=12632518271,material="brick"):
    grid=Grid()
    _,s,_=load_map(grid,Path('.cache/osm'))
    door=next(d for group in s.entrances.values() for d in group if d.node==node)
    points=extract(grid,Point(door.origin).buffer(3),'CA_AlamedaCo_3_2021',classes=(0,1,2,6),point_source_ids=True)
    old=next(r['threshold'] for r in json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows'] if r['node']==door.node)
    delta=points[:,:2]-door.origin
    x,z=delta@door.axis,delta@door.normal
    points=points[(points[:,3]==points[:,4])&(abs(points[:,2]-old)<.65)&(abs(x)<=door.width/2+.25)&(z>=.05)&(z<=1.55)&(points[:,5]==603)]
    near=door.origin+.08*door.normal+np.linspace(-.45,.45,5)[:,None]*door.width*door.axis
    # Trace the center and edges out beyond the end of the blending strip.
    ds=np.arange(.05,4.001,.05)
    lines=np.array([door.origin+dx*door.axis+ds[:,None]*door.normal for dx in (-.4,0,.4)])
    xy=np.vstack([points[:,:2],near,lines.reshape(-1,2)])
    results={};saved=[]
    for folder in folders:
        m=json.loads((folder/'manifest.json').read_bytes());org=np.array(m['assembled_origin_east_up_south_m'])
        scene=trimesh.load_scene(folder/'campus.glb',process=False)
        y=np.full(len(xy),np.nan);sill=[]
        for n in scene.graph.nodes_geometry:
            t,k=scene.graph[n];off=org+t[:3,3];mesh=scene.geometry[k]
            if '_'+material+'_' in n:
                if (mesh.bounds[0,[0,2]]+off[[0,2]]>xy.max(axis=0)).any() or (mesh.bounds[1,[0,2]]+off[[0,2]]<xy.min(axis=0)).any():continue
                y=np.fmax(y,mesh_heights(mesh,xy-off[[0,2]])+off[1])
            elif n.endswith('_mapped_doors'):
                verts=mesh.vertices+off;d=verts[:,[0,2]]-door.origin
                frame=(abs(d@door.axis)<door.width*.5+.08)&(abs(d@door.normal-.16)<.002)
                if frame.any():sill.extend(verts[frame,1].tolist())
        sill=min(sill)
        a,b=np.split(y[:len(points)+5],[len(points)])
        curve=y[len(points)+5:].reshape(3,-1);saved.append(curve)
        assert np.isfinite(a).any()
        results[folder.name]=dict(held_points=int(np.isfinite(a).sum()),available_returns=len(points),held_mae_m=float(np.nanmean(abs(a-points[:,2]))),
            frame_sill_m=sill,sill_pavement_max_gap_m=float(np.nanmax(abs(b-sill))) if np.isfinite(b).any() else None,sill_pavement_probes=int(np.isfinite(b).sum()),
            profile_max_adjacent_change_m=float(np.nanmax(abs(np.diff(curve,axis=1)))))
    far=abs(saved[0][:,ds>=2.6]-saved[1][:,ds>=2.6])
    results['outside_transition']=dict(paired=int(np.isfinite(far).sum()),max_delta_m=float(np.nanmax(far)) if np.isfinite(far).any() else None)
    return results

if __name__=='__main__':
    folders=list(map(Path,sys.argv[1:3]))
    results=run(folders,int(sys.argv[3]),sys.argv[4]) if len(sys.argv)>3 else run(folders)
    print(json.dumps(results,indent=2))
