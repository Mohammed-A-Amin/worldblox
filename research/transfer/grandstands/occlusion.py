"""Measure overlapping campus surfaces and identify source meshes at the street camera."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh,feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run(folder,grade,survey):
    m=json.loads((folder/'manifest.json').read_bytes())
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    views=json.loads((folder/'cameras.json').read_bytes())
    owners=feature_nodes(scene,m['features'],None)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    grid=Grid(m['bounds_wsen']);bs,_,_=load_map(grid,Path('.cache/osm'))
    out={}
    for fid,poly,_ in bs:
        if not grade.get(fid,{}).get('blocks'):continue
        raw=extract(grid,poly,survey,classes=(0,1,2,6,8))
        raw=raw[raw[:,3]==raw[:,4]]
        xy=raw[:,:2]
        targets=[n for n in owners[fid] if n.endswith('_building')]
        seating=mesh_heights(_world_mesh(scene,targets,origin),xy)
        cam=next(v for v in views if v['feature']==fid)
        eye=np.array(cam['eye'])+origin
        forward=np.array(cam['target'])+origin-eye;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right)
        up=np.cross(right,forward)
        xx,yy=np.meshgrid(np.arange(4,800,8),np.arange(4,520,8))
        rays=forward+((xx.ravel()-400)*1.5/800)[:,None]*right+((260-yy.ravel())*1.5/800)[:,None]*up
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        screen=np.full(len(rays),'',dtype=object);near=np.full(len(rays),np.inf)
        raised={}
        for n in scene.graph.nodes_geometry:
            tr,k=scene.graph[n]
            bounds=trimesh.transform_points(trimesh.bounds.corners(scene.geometry[k].bounds),tr)+origin
            lo=bounds.min(axis=0);hi=bounds.max(axis=0)
            west,north,east,south=poly.bounds
            if hi[0]<west-8 or lo[0]>east+8 or hi[2]<north-8 or lo[2]>south+8:continue
            mesh=_world_mesh(scene,[n],origin)
            hit,ids,_=mesh.ray.intersects_location(np.broadcast_to(eye,rays.shape),rays,multiple_hits=False)
            dist=np.linalg.norm(hit.reshape(-1,3)-eye,axis=1)
            better=dist<near[ids];screen[ids[better]]=n;near[ids[better]]=dist[better]
            if n in targets:continue
            mask=(xy[:,0]>=lo[0])&(xy[:,0]<=hi[0])&(xy[:,1]>=lo[2])&(xy[:,1]<=hi[2])
            if not mask.any():continue
            h=mesh_heights(mesh,xy[mask])
            dz=h-seating[mask]
            over=(dz>.04)&(dz<1.85)
            if over.any():
                z=raw[mask][over,2]
                raised[n]=dict(count=int(over.sum()),median_above_m=float(np.median(dz[over])),
                    overlap_mae_m=float(abs(h[over]-z).mean()),seating_mae_m=float(abs(seating[mask][over]-z).mean()))
        labels,counts=np.unique(screen,return_counts=True)
        indexes=np.argsort(counts)[::-1]
        pixels={str(labels[i]):int(counts[i]) for i in indexes[:14]}
        # Store source labels by screen position for diagnosis against the fixed render.
        codes={k:i for i,k in enumerate(labels)}
        np.savez_compressed(folder/(fid+'-camera-sources.npz'),codes=np.array([codes[k] for k in screen]).reshape(xx.shape),
                            labels=np.array(labels,dtype=str),distance_m=near.reshape(xx.shape))
        out[fid]=dict(reference_positions=len(raw),overlapping_nodes=raised,camera_pixels=pixels)
    return out


if __name__=='__main__':
    folder,grade,dest,survey=sys.argv[1:]
    Path(dest).write_text(json.dumps(run(Path(folder),json.loads(Path(grade).read_bytes()),survey),indent=2)+'\n')
