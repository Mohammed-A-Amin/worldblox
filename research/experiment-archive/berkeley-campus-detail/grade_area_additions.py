import json
from pathlib import Path
import runpy
import sys
import numpy as np
import trimesh
from benchmark_native import geometry_columns, once
from native_crosswalk import add_big_c, add_north_gate_markings
from worldblox.export import write_json

review=Path("build/berkeley-campus-detail")
build=Path(sys.argv[1])
area=review/"area-reviews"
place=once(build)
manifest=json.loads((build/"Rebuilt/geometry/manifest.json").read_bytes())
src=json.loads((build/"Rebuilt/geometry/sources.json").read_bytes())
origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
meta=json.loads((place.parent/"conversion.json").read_bytes())
prefixes=("r00_c04_asphalt","r00_c04_concrete","r00_c04_pavers","r00_c04_ground","r00_c04_paint","r00_c10_ground","r00_c10_grass")
entries={entry["key"]:entry for entry in meta["meshes"] if entry["node"].startswith(prefixes)}
reader=runpy.run_path(str(area/"02"/"check_crosswalk.py"))["selected_payloads"]
packed=reader(place,entries.keys())
scene=trimesh.Scene()
for k,entry in entries.items():
    vert=(geometry_columns(entry,packed[k])[0].reshape(-1,3).astype(float)+entry["center"])*meta["metersPerStud"]
    m=trimesh.Trimesh(vert,np.arange(len(vert)).reshape(-1,3),process=False)
    scene.add_geometry(m,node_name=entry["node"]+f"-native-chunk-{entry['chunk']}",geom_name=k)
marks=add_north_gate_markings(scene,origin)
print(marks["counts"],flush=True)
detail=add_big_c(scene,origin,area/"04",src["map"])
print(detail,flush=True)
write_json(review/"area-additions-attachment.json",dict(north_gate=marks,big_c=detail))
