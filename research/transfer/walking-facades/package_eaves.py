"""Package roof-edge extensions with opacity and thickness treated as estimates."""
import json
from pathlib import Path
import numpy as np
import trimesh

from package_ledges import run,_world_mesh,mesh_heights
from ledge_grade import grade

if __name__=="__main__":
    root=Path(__file__).parent
    base=Path("build/campus-art-bay-panels");out=Path("build/campus-surveyed-eaves")
    rows=json.loads((root/"eave-transfer.json").read_bytes())["rows"]
    m=json.loads((base/"manifest.json").read_bytes());origin=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    terrain=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if n.endswith("_ground")],origin)
    edges=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]
    cams=[]
    for row in rows:
        if row["host"] not in ("w109190447","w826209393"):continue
        edge=edges[row["edge"]];feat,=row["features"]
        a,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
        target=o+.5*(feat["start_m"]+feat["end_m"])*a
        eye=target+8*n+4*a
        ground=mesh_heights(terrain,eye[None])[0]
        cams.append(dict(eye=([eye[0],ground+1.65,eye[1]]-origin).tolist(),
                         target=([target[0],feat["height_m"]-.6,target[1]]-origin).tolist()))
    run(base,rows,out,False,transfer_views=cams,trial_key="surveyed_eaves")
    (root/"eave-mesh-grade.json").write_text(json.dumps(grade(base,out,"surveyed_eaves"),indent=2)+"\n")
