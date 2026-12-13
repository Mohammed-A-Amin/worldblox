from pathlib import Path
import importlib.util
import numpy as np
import trimesh
from benchmark_native import once
from audit_native_walls import read_manifest
p=Path(__file__).resolve().parent
lookup=p.parents[0]/'47/build_portal.py'
# Only reuse the small streamed payload decoder without importing the standalone Birge scripts.
import sys
sys.path.insert(0,str(p.parents[1]/'47'))
from build_portal import payload_geometry
from worldblox.architectural_facade import WallFrame
import json
build=p.parents[2]/'ground-photo-campus-v4-verified'
origin=np.asarray(read_manifest(build)['assembled_origin_east_up_south_m'])
r=json.loads((p/'registered-west-ground-photo-campus-v4-verified.json').read_text())
start=np.asarray(r['wall_start_east_south_m'])-origin[[0,2]]
axis=np.asarray(r['station_unit_east_south'])
f=WallFrame.from_edge(start,start+axis*59.605)
name='r03_c07_w669491478_0_0_0_building'
geo=payload_geometry(once(build),lambda n:n in [name+'-wall-finish','Collision-'+name])
for key,mesh in geo.items():
 m=trimesh.Trimesh(f.project(mesh.vertices),mesh.faces,process=True)
 print(key,'bounds frame',m.bounds.round(4).tolist(),'watertight',m.is_watertight,'volume',m.is_volume,'winding',m.is_winding_consistent)
 print([(len(i.faces),i.is_watertight,i.is_winding_consistent) for i in m.split(only_watertight=False)])
 print('local plane faces',sum((abs(m.triangles[:,:,2])<.02).all(axis=1)))
