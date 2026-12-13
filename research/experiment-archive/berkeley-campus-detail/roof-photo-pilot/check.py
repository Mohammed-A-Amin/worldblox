from pathlib import Path
import json
import runpy
import sys
import numpy as np
import trimesh
from benchmark_native import geometry_columns, load_place, once
from observed_roofs import CORE_ROOFS,project_observed_roofs
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.studio_preview import pack_compiled_region
from worldblox.survey import prepare_survey

root = Path("build/berkeley-campus-detail")
where = Path(sys.argv[1])
out = root/"roof-photo-pilot"
place = once(where)
meta,_,blobs,_,_=load_place(place)
manifest=json.loads((where/"Rebuilt/geometry/manifest.json").read_bytes())
survey=prepare_survey(Grid(),Path(".cache/worldblox"),source="alameda",imagery=True)
scene=trimesh.Scene()
anchors={}
for item in meta["meshes"]:
    node=item["node"]
    if not (node.endswith("_building-roof-finish") and any(f"_{fid}_" in node for fid in CORE_ROOFS)):
        continue
    tri=geometry_columns(item,blobs[item["key"]])[0].astype(float)
    tri=(tri+item["center"])*meta["metersPerStud"]
    anchors[node]=tri
    m=trimesh.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)
    scene.add_geometry(m,node_name=node,geom_name=node)
receipt=project_observed_roofs(scene,manifest,survey)
for node in scene.graph.nodes_geometry:
    matrix,key=scene.graph[node]
    moved=trimesh.transform_points(scene.geometry[key].vertices,matrix).reshape(-1,3,3)
    np.testing.assert_array_equal(moved,anchors[node])
scene.export(out/"campanile-block-photo-roofs.glb")
write_json(out/"projection.json",receipt)
print([(s["feature"],s["texture_size_px"],s["source_fraction"]) for s in receipt["surfaces"]],flush=True)
