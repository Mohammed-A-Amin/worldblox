from pathlib import Path
import numpy as np
import trimesh
from benchmark_native import geometry_columns, load_place, once, read
from native_latimer_plaza import replay_latimer_plaza, HOST

root=Path("build/berkeley-campus-detail")
compiled=root/"ground-photo-campus"
r=read(compiled/"Rebuilt/geometry/manifest.json")
meta,layout,blobs,_,_=load_place(once(compiled))
source=next(x for x in meta["meshes"] if x["node"]=="Collision-"+HOST)
positions=geometry_columns(source,blobs[source["key"]])[0]
xyz=((positions+source["center"])*.28).reshape(-1,3)
mesh=trimesh.Trimesh(vertices=xyz,faces=np.arange(len(xyz)).reshape(-1,3),process=False)
wrap=trimesh.Scene()
wrap.add_geometry(mesh,node_name=HOST,geom_name=HOST)
before=len(layout["modules"])
receipt=replay_latimer_plaza(wrap,r,layout["modules"],root/"area-reviews/44")
assert set(wrap.graph.nodes_geometry)=={HOST,*receipt["nodes"]}
assert before-len(layout["modules"])==89
print(receipt)
