"""Apply the compiler hook to a v2 copy, then independently grade that serialized place."""
import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from candidate import depth
from inspect_host import wall
from native_doe_north_portico import COLLISION, FEATURE, RECESS, ROOF_NODES, WALL, replay_doe_north_portico
from surveyed_crossings import checksum
from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent.parent/"ground-photo-campus-v2"
SAMPLE = HERE/"compiler-verification"
SAMPLE.mkdir(exist_ok=True)
original = once(BUILD)
place = SAMPLE/original.name
shutil.copyfile(original,place)
shutil.copyfile(original.with_name("conversion.json"),place.with_name("conversion.json"))
manifest = read_manifest(BUILD)
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
receipt = replay_doe_north_portico(place,manifest,HERE)
assert checksum(place) == receipt["place_sha256"]
assert checksum(original) == receipt["input_place_sha256"]


def index(path):
    entries, placements = None, {}
    for (name,*_), value in streamed_values(path,{"manifest","FacadeBatches","LocalFacadePlacements"}):
        data = json.loads(value)
        if name=="manifest":
            entries = data
        else:
            rows = data["modules"] if name=="LocalFacadePlacements" else data
            placements.update({row["id"]:row for row in rows})
    return entries, placements


def blob_hashes(path, folder):
    return {(key,chunk):sha256(text.encode()).digest()
            for (_,key,chunk),text in streamed_values(path,{folder})}


stock,old_layout = index(original)
edited,new_layout = index(place)
assert read(place.with_name("conversion.json")) == {"place":place.name, **edited}
assert edited["triangles"] == sum(info["faces"] for info in edited["meshes"])
suppressed = set(receipt["suppressed_stock_ids"])
assert new_layout == {ident:row for ident,row in old_layout.items() if ident not in suppressed}
stock_nodes = {info["key"]:info for info in stock["meshes"]}
modified_nodes = {info["key"]:info for info in edited["meshes"]}
replacement = {key for key,info in stock_nodes.items() if info["node"] in {COLLISION,WALL}}
addition = modified_nodes.keys() - stock_nodes.keys()
assert set(receipt["mesh_triangles"]) == {modified_nodes[key]["node"] for key in addition}
unchanged = stock_nodes.keys() - replacement
assert all(stock_nodes[key] == modified_nodes[key] for key in unchanged)
roof_keys = {key for key,info in stock_nodes.items() if info["node"] in ROOF_NODES}
assert len(roof_keys) == 2 and roof_keys <= unchanged
stock_geometry = blob_hashes(original,"Geometry")
edited_geometry = blob_hashes(place,"Geometry")
assert {key:body for key,body in stock_geometry.items() if key[0] in unchanged} == {
    key:body for key,body in edited_geometry.items() if key[0] in unchanged
}
assert blob_hashes(original,"Images") == blob_hashes(place,"Images")

left,right,low,high = read(HERE/"review.json")["placement"]["cut_station_and_elevation_m"]
walkable = {key for key,info in modified_nodes.items() if info["walkable"] and
            info["node"].startswith("r02_c04_") and any(kind in info["node"]
            for kind in ("ground","concrete","brick","asphalt","gravel","stairs"))}
wanted = walkable | replacement | addition
bytes_by_key = defaultdict(list)
for (_,key,chunk), data in streamed_values(place,{"Geometry"},keys=wanted):
    bytes_by_key[key].append((chunk,data))

visual,collision,ground = [],[],[]
for key,chunks in bytes_by_key.items():
    info = modified_nodes[key]
    blob = base64.b64decode("".join(text for _,text in sorted(chunks)),validate=True)
    pos = geometry_columns(info,blob)[0].astype(float)
    points = wall((pos+info["center"])*edited["metersPerStud"]+origin)
    if key in walkable:
        lo,hi = points.min(axis=1),points.max(axis=1)
        use = (hi[:,0]>left)&(lo[:,0]<right)&(hi[:,2]>-2.2)&(lo[:,2]<2)&(hi[:,1]<90.8)
        ground.append(points[use])
    else:
        if not info.get("collisionProxy"):
            visual.append(points)
        if info["walkable"]:
            collision.append(points)
visual,collision,ground = map(np.concatenate,(visual,collision,ground))
grid = np.array([(station,height) for station in np.linspace(left+.24,right-.24,29)
                 for height in np.linspace(low+.22,high-.22,39)])
appearance = depth(visual,grid)
navigable = depth(collision,grid)
assert np.isfinite(appearance).all() and np.isfinite(navigable).all()
assert (navigable<=appearance+2e-5).all() and np.max(appearance)<-.65
floor=read(HERE/"review.json")["placement"]["floor_m"]
tread = np.array([(station,outward) for station in np.linspace(33.1,35.9,7)
                  for outward in np.linspace(-2.15,.04,7)])
approach = np.array([(station,outward) for station in np.linspace(33.1,35.9,7)
                     for outward in (.16,.42,.85,1.4)])
floor_faces=collision[np.max(abs(collision[:,:,1]-floor),axis=1)<1e-5]
tread_sweep=depth(floor_faces[:,:,[0,2,1]],tread)
substrate=depth(ground[:,:,[0,2,1]],tread)
approach_sweep=depth(ground[:,:,[0,2,1]],approach)
assert np.isfinite(tread_sweep).all() and np.isfinite(substrate).all() and np.isfinite(approach_sweep).all()
assert np.max(substrate-tread_sweep)<.02
result = {
    "status":"Verified serialized v2 replay",
    "receipt":receipt,
    "untouched_geometry_payload_chunks":sum(key[0] in unchanged for key in stock_geometry),
    "untouched_roof_nodes":sorted(ROOF_NODES),
    "visual_and_collision_probes":len(grid),
    "tread_probes":len(tread),
    "approach_probes":len(approach),
    "max_ground_above_recess_floor_m":float(np.max(substrate-tread_sweep)),
    "door_floor_minus_approach_m":[float(floor-approach_sweep.max()),float(floor-approach_sweep.min())],
    "all_unrelated_facade_placements_exact":True,
}
write_json(HERE/"compiler-readback.json",result)
print(json.dumps(result,indent=2))
