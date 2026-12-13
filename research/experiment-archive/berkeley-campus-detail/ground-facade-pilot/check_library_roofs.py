from pathlib import Path
import sys
import numpy as np
import trimesh
from native_library_roofs import replay_library_roofs, read
p=Path("build/berkeley-campus-detail")
area=p/"area-reviews/28"
sys.path.insert(0,str(area))
from probe import load_roofs
m,g=load_roofs(p/"ground-photo-final")
origin=np.array(m["assembled_origin_east_up_south_m"])
surface=trimesh.Scene()
proxies={}
review=read(area/"roof-patch.json")
for fid,row in review["buildings"].items():
 for name in (row["remove_visual"],row["collision_node"]):
  mesh=g[fid][name].copy().apply_translation(-origin)
  if name.startswith("Collision-"):
   proxies[name.removeprefix("Collision-")]=(np.eye(4),mesh)
  else:
   surface.add_geometry(mesh,node_name=name,geom_name=name)
results=replay_library_roofs(surface,proxies,m,area)
for q in results:
 print(q["feature"],q["replacement_triangles"],q["footprint_drift_m2"],q["nodes"])
 for node in q["nodes"]:
  assert surface.geometry[node].visual.material.name.startswith("worldblox-")
for proxy in proxies.values():
 assert proxy[1].is_empty is False
