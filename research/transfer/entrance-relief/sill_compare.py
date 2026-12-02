"""Compare serialized sill placement at the five sample positions and inspect moved doors."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def read(path):
    return json.loads(path.read_bytes())


def compare(folders, receipts):
    before, after = [read(p) for p in receipts]
    old = {r["node"]:r for r in before["rows"]}
    rows = []
    manifests = [read(folder/"manifest.json") for folder in folders]
    assert [m["assembly_sha256"] for m in manifests] == [before["source"],after["source"]]
    _, scenery, _ = load_map(Grid(manifests[0]["bounds_wsen"]), Path(".cache/osm"), path_entries=True)
    doors = {d.node:d for ds in scenery.entrances.values() for d in ds}
    scenes = [trimesh.load_scene(p/"campus.glb",process=False) for p in folders]
    names = [feature_nodes(scene,m["features"],None) for scene,m in zip(scenes,manifests)]
    for r in after["rows"]:
        prior = old[r["node"]]
        if abs(r["threshold"]-prior["threshold"]) < .001:
            continue
        d = doors[r["node"]]
        result = dict(node=d.node,kind=r["kind"],name=r["name"])
        for label, rec, scene, index, manifest in zip(("before","after"),(prior,r),scenes,names,manifests):
            origin = np.array(manifest["assembled_origin_east_up_south_m"])
            opening = rec["kind"] == "mapped_access_points"
            parts = [n for n in index[rec["building"]] if n.endswith("_building" if opening else "_mapped_doors")]
            mesh = _world_mesh(scene,parts,origin)
            delta = mesh.vertices[:,[0,2]]-d.origin
            depth = delta@d.normal
            # Reread the lower vertices on the recessed back wall or raised frame.
            mask = (abs(delta@d.axis)<=d.width/2+.08) & (abs(depth-(-.16 if opening else .16))<.002)
            values=mesh.vertices[mask,1]
            if not len(values):
                raise ValueError(f"No sill vertices on {rec['node']}")
            sill = values[np.argmin(abs(values-rec["threshold"]))]
            if abs(sill-rec["threshold"])>.005:
                raise ValueError(f"Sill does not match export record on {rec['node']}")
            heights = [v for v in rec["paving_m"] if v is not None]
            result[label]=dict(sill_m=float(sill),contacts=len(heights),
                               max_abs_gap_m=max((abs(sill-v) for v in heights),default=None))
        rows.append(result)
    camera_id = max((r for r in rows if r["kind"]=="mapped_doors" and r["before"]["contacts"]==5),
                    key=lambda r:r["before"]["max_abs_gap_m"]-r["after"]["max_abs_gap_m"])["node"]
    d=doors[camera_id]
    out=np.r_[d.normal[0],0,d.normal[1]]
    along=np.r_[d.axis[0],0,d.axis[1]]
    sill=np.array([d.origin[0],old[camera_id]["threshold"],d.origin[1]])-origin
    camera=dict(node=camera_id,eye=(sill+out*2.5+along*0.4+[0,1.55,0]).tolist(),target=(sill+[0,.48,0]).tolist())
    (folders[1]/"cameras.json").write_text(json.dumps([camera],indent=2)+"\n")
    return dict(changed=rows,camera=camera_id,omitted_nodes=sorted(old.keys()-{r["node"] for r in after["rows"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs=2,type=Path)
    p.add_argument("receipts",nargs=2,type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(compare(args.folders,args.receipts),indent=2)+"\n")
