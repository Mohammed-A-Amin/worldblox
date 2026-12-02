"""Pack the latest owner tile and independently sample its balcony and facade vertices in Studio."""
import json
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import trimesh

from scripts.preview_south_hall import pack_glb


def main(out, clock_time=None):
    root=Path("build/campus-surveyed-eaves")
    out.mkdir(exist_ok=True)
    m=json.loads((root/"manifest.json").read_bytes())
    host="w24025043"
    tile=next(f["owner"] for f in m["features"] if f["id"]==host)
    row=next(t for t in m["tiles"] if t["id"]==tile)
    glb=root/row["glb"]
    sc=trimesh.load_scene(glb,process=False)
    cams=json.loads(Path("build/campus-art-bay-panels/cameras.json").read_bytes())
    scale=m["meters_per_stud"]
    camera={k:((np.array(cams[0][k])-row["translation_in_assembled_m"])/scale).tolist() for k in ("eye","target")}
    probes={}
    for name in sc.graph.nodes_geometry:
        if "_"+host+"_" not in name or not name.endswith(("_bay_backing","_repeated_projections")):continue
        tf,key=sc.graph[name];mesh=sc.geometry[key].copy();mesh.apply_transform(tf)
        xyz=np.unique(mesh.vertices,axis=0)
        probes[name]=dict(samples=(xyz[np.linspace(0,len(xyz)-1,25,dtype=int)]/scale).tolist(),faces=len(mesh.faces))
    assert len(probes)==2
    place=out/"Art Practice.rbxlx"
    preview=dict(title="Worldblox | Anthropology and Art Practice",camera=camera,probeParts=probes)
    if clock_time is not None:preview["clockTime"]=clock_time
    meta=pack_glb(glb,place,preview=preview)
    assert meta["sha256"]==row["sha256"]
    receipt=run_path("research/transfer/paving-material/verify_place.py")["verify"](glb,place)
    (out/"packed-check.json").write_text(json.dumps(receipt,indent=2)+"\n")
    builder=Path("scripts/preview_south_hall.luau").read_text()
    check=Path(__file__).with_name("studio_bay_check.luau").read_text()
    (out/"preview.luau").write_text(builder.replace("    data:Destroy()",check+"\n    data:Destroy()"))
    print(receipt)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/studio-art-balconies"),
         float(sys.argv[2]) if len(sys.argv)>2 else None)
