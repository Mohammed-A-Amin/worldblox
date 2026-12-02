"""Test the altered roof patches against floor-return beam trajectories and roof echoes."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from covered_route_portals import FLIGHTS,route
from returns_fit import extract
from terrace_rays import visibility
from two_portal_passage import fit
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def run(base,candidate,record):
    r=json.loads(record.read_bytes());grid,f,host=route(r['way'],r['building'])
    level=fit(r)['floor_m'];meshes=[]
    for folder in [base,candidate]:
        m=json.loads((folder/'manifest.json').read_bytes());t=next(t for t in m['tiles'] if t['id']==next(z['owner'] for z in m['features'] if z['id']==r['building']))
        scene=trimesh.load_scene(folder/t['glb'],process=False);node=next(n for n in scene.graph.nodes_geometry if '_'+r['building']+'_' in n and n.endswith('_building'))
        meshes.append(_world_mesh(scene,[node],np.array(m['assembled_origin_east_up_south_m'])+t['translation_in_assembled_m']))
    x,z=np.meshgrid(*[np.arange(lo+.05,hi,.15) for lo,hi in np.array(f.geometry.buffer(5).bounds).reshape(2,2).T])
    xy=np.column_stack((x.ravel(),z.ravel()))
    tops=[mesh_heights(mesh,xy) for mesh in meshes]
    changed=(tops[0]-tops[1])>.20
    if not changed.any():return dict(changed_cells=0)
    cells=xy[changed];tree=cKDTree(cells)
    out=dict(changed_cells=len(cells),estimated_area_m2=len(cells)*.15**2,flights={})
    for flight in FLIGHTS:
        raw=extract(grid,f.centerline.buffer(18),flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True,gps_time=True)
        beam,_=visibility(raw,level)
        # A first echo near the walking level implies clear air above that point
        # along the beam up to sensor range. Include all modeled surfaces in front.
        beam=beam[tree.query(beam[:,:2])[0]<6]
        vec=np.column_stack((beam[:,3],np.ones(len(beam)),beam[:,4]))
        vec/=np.linalg.norm(vec,axis=1)[:,None]
        starts=beam[:,[0,2,1]]+.20*vec
        obscured=[]
        for mesh in meshes:
            hits,ids,_=mesh.ray.intersects_location(starts,vec,multiple_hits=False)
            blocked=np.zeros(len(beam),bool)
            if len(ids):blocked[ids]=True
            obscured.append(blocked)
        near=tree.query(raw[:,:2])[0]<.12
        q=raw[near]
        zpred=[mesh_heights(mesh,q[:,:2]) for mesh in meshes]
        ok=np.isfinite(zpred[0]+zpred[1])
        out['flights'][flight]=dict(nearby_floor_rays=len(beam),blocked_before=int(obscured[0].sum()),blocked_after=int(obscured[1].sum()),
                                 freed=int(sum(obscured[0]&~obscured[1])),newly_blocked=int(sum(~obscured[0]&obscured[1])),
                                 near_changed_patch=int(sum(ok)),close_to_old_top=int(sum(ok&(abs(q[:,2]-zpred[0])<.20))),
                                 close_to_new_top=int(sum(ok&(abs(q[:,2]-zpred[1])<.20))),
                                 old_only=int(sum(ok&(abs(q[:,2]-zpred[0])<.20)&(abs(q[:,2]-zpred[1])>=.20))),
                                 new_only=int(sum(ok&(abs(q[:,2]-zpred[1])<.20)&(abs(q[:,2]-zpred[0])>=.20))))
    return out


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
