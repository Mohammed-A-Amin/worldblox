from collections import defaultdict
import base64
from pathlib import Path
import sys

import numpy as np
import trimesh
from shapely import contains_xy

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from build_pilot import package
from fit import OUTLINE, score
from native_physics_clerestory import FEATURE, ROLES, SIBLINGS, replay_physics_clerestory
from probe import HERE, inputs
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.survey import HALO

BUILD = HERE.parents[1]/(sys.argv[1] if len(sys.argv)>1 else "ground-photo-campus-v2")
source = once(BUILD)
manifest = read_manifest(BUILD)
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
SCALE=.28


def extract(place, select):
    index = read(place.with_name("conversion.json"))
    wanted = {m["key"]:m for m in index["meshes"] if select(m["node"])}
    chunks=defaultdict(list)
    for (_,key,chunk),data in streamed_values(place,{"Geometry"},keys=wanted):
        chunks[key].append((chunk,data))
    result=defaultdict(list)
    for key,info in wanted.items():
        blob=base64.b64decode("".join(v for _,v in sorted(chunks[key])),validate=True)
        pos=(geometry_columns(info,blob)[0]+info["center"])*SCALE
        result[info["node"]].append(pos)
    return {node:np.concatenate(pieces) for node,pieces in result.items()}


def mesh(tri):
    pts=np.asarray(tri).reshape(-1,3)
    return trimesh.Trimesh(pts,np.arange(len(pts)).reshape(-1,3),process=False)


before=extract(source,lambda node: any(f"_{owner}_" in node for owner in (FEATURE,*SIBLINGS)))
scene=trimesh.Scene()
collision={}
for node,tri in before.items():
    if node.startswith("Collision-"):
        collision[node.removeprefix("Collision-")]=(np.eye(4),mesh(tri))
    else:
        scene.add_geometry(mesh(tri),node_name=node,geom_name=node)
untouched=set(scene.graph.nodes_geometry)
receipt=replay_physics_clerestory(scene,manifest,HERE)
assert set(scene.graph.nodes_geometry)-untouched==set(ROLES.values())
for node in untouched:
    np.testing.assert_allclose(scene.geometry[node].triangles,before[node],rtol=0,atol=1e-10)

out=HERE/("compiler-verify-"+BUILD.name)
out.mkdir(exist_ok=True)
center=np.asarray([889.7,123.9,322.9])-origin
view={"id":"Physics South clerestory",
      "eye":((center+[22,20,16])/.28).tolist(),"target":(center/.28).tolist()}
repacked=package(scene,"Physics South clerestory native verification",out,{},[],[view],checksum(source),
                 collision_proxies=collision)
after=extract(repacked,lambda name:True)
meta=read(repacked.with_name("conversion.json"))
assert all(not info["walkable"] and not info.get("collisionProxy") for info in meta["meshes"]
           if info["node"] in ROLES.values())
for node,tri in before.items():
    np.testing.assert_allclose(after[node],tri,rtol=0,atol=3e-6)

_,_,(_,holdout)=inputs()
xx,zz=np.meshgrid(np.arange(878,906)+.5,np.arange(307,338)+.5)
targets=holdout[zz.astype(int)+HALO,xx.astype(int)+HALO]
mask=contains_xy(OUTLINE.buffer(-.6),xx,zz)&np.isfinite(targets)
probes=np.c_[xx[mask],zz[mask]]-origin[[0,2]]
points=targets[mask]
assert len(points)==67
measures={}
for label,geometry in (("native_before",before),("packed_after",after)):
    tri=np.concatenate([t for node,t in geometry.items() if not node.startswith("Collision-")])
    measures[label]=score(mesh_heights(mesh(tri),probes)+origin[1],points)
assert measures["packed_after"]["mae"]<.5 and measures["packed_after"]["p90"]<.65
assert measures["native_before"]["mae"]-measures["packed_after"]["mae"]>1.4
verify={
    "source_native":str(source),
    "source_native_sha256":checksum(source),
    "native_readback":str(repacked),
    "withheld_survey":measures,
    "original_nodes_exact_to_3_um":len(before),
    "unchanged_collision_nodes":sorted(collision),
    "compiler":receipt,
}
write_json(out/"compiler-readback.json",verify)
print(verify)
