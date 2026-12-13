"""Exercise the Birge aperture and connector repair against the latest native scene."""
import json
from hashlib import file_digest

import numpy as np
import trimesh

from audit_native_walls import native_walls, read_manifest, streamed_values
from benchmark_native import once, read
from build_pilot import kits, package
from build_portal import BUILD, HERE, HOST, OBS, EDGE_ID, FEATURE, payload_geometry, sample_ground
from campus_kits import expand
from facade_detail import cut_openings, plan_recesses, recessed_kits
from grade_ground_photo_facade import first_depth
from ground_photo_facades import merge_photo_cut
from native_birge_entry import APRON_NODE, prepare_birge_entry
from realism_study import tint_shell
from worldblox.architectural_facade import WallFrame
from worldblox.architectural_materials import metric_uv, refined_kit
from worldblox.export import write_json
from worldblox.grid import Grid

source = read_manifest(BUILD)
old = once(BUILD)
origin = np.asarray(source["assembled_origin_east_up_south_m"])
edge = read(OBS)["features"][EDGE_ID]
start = np.asarray(edge["start"]) - origin[[0, 2]]
end = start + np.asarray(edge["axis"]) * edge["length_m"]
frame = WallFrame.from_edge(start, end)
payload = payload_geometry(
    old, lambda node: node in {"Collision-"+HOST, APRON_NODE, "r02_c05_ground", "r02_c06_ground"},
)
scene = trimesh.Scene()
scene.add_geometry(payload["Collision-"+HOST],node_name=HOST,geom_name=HOST)
for node in (APRON_NODE,"r02_c05_ground","r02_c06_ground"):
    scene.add_geometry(payload[node].copy(),node_name=node,geom_name=node)
placed = []
for (kind,*_), text in streamed_values(old,{"LocalFacadePlacements","FacadeBatches"}):
    document = json.loads(text)
    rows = document["modules"] if kind == "LocalFacadePlacements" else document
    for row in rows:
        if row["feature"] != FEATURE or np.dot(row["along"],edge["axis"]) < 0.99998:
            continue
        if abs(frame.project([row["xyz"]])[0,2])>0.3:
            continue
        row["kit"] = row["kit"].removeprefix("Inset-")
        placed.append(row)
print("placements",[(row["wall"],row["id"]) for row in placed[:3]])
wall_ids = {row["wall"] for row in placed}
if not wall_ids:
    wall_ids = {FEATURE+"-0-0"}  # The optional wall could be completely sheltered.
wall_id, = wall_ids
wall = {"id":wall_id,"feature":FEATURE,"tile":"r02_c05","assembly_edge_m":[start,end],"profile":"modern_grid"}
templates = refined_kit(expand(kits(HERE/"test-assets"),art_directed=True))
openings = recessed_kits(templates)
prefix, cutters, receipt = prepare_birge_entry(scene,source,[wall],placed,templates,OBS.parent,HERE)
tile = next(tile for tile in Grid(source["bounds_wsen"]).tiles() if tile.key=="r02_c05")
base_host=payload["Collision-"+HOST]
sections = [(FEATURE,0,None,None,None,tile,base_host.triangles)]
recess, _, planned, _, _ = plan_recesses(placed,{wall_id:wall},sections,templates,openings)
merge_photo_cut(recess[prefix],cutters)
_, area = cut_openings(base_host,np.eye(4),recess[prefix])
np.testing.assert_allclose(area, planned+receipt["replaced_wall_m2"],rtol=.002)
fixed = scene.geometry[APRON_NODE]
np.testing.assert_array_equal(fixed.faces,payload[APRON_NODE].faces)
np.testing.assert_array_equal(fixed.vertices[:,1],payload[APRON_NODE].vertices[:,1])

terrain = trimesh.util.concatenate([payload["r02_c05_ground"],payload["r02_c06_ground"]])
old_surface = trimesh.util.concatenate([terrain,payload[APRON_NODE]])
new_surface = trimesh.util.concatenate([terrain,fixed])
stations = np.linspace(.70,2.67,17)
offsets = np.linspace(.035,2.30,15)
sample_s,sample_depth = np.meshgrid(stations,offsets)
eye_points = frame.position(np.c_[sample_s.ravel(),np.full(sample_s.size,63.)],sample_depth.ravel())
def heights(mesh, points=eye_points):
    direction = np.broadcast_to([0,-1,0],points.shape).copy()
    hits,ids,_=mesh.ray.intersects_location(points,direction,multiple_hits=False)
    assert len(ids)==len(points)
    return hits[np.argsort(ids),1]+origin[1]
before,after=heights(old_surface),heights(new_surface)
assert np.max(after) < 98.50
assert np.max(before)-np.max(after) > .30
connector_eyes = frame.position(
    np.c_[np.zeros(len(offsets)), np.full(len(offsets),63.)],offsets,
)
connector_delta=abs(heights(old_surface,connector_eyes)-heights(new_surface,connector_eyes))
assert connector_delta.max() < .001

roles = {node:node.rsplit("_",1)[1] for node in scene.graph.nodes_geometry if "_ground_photo_" in node}
cut_areas=[]
surface = tint_shell(scene,{HOST:"concrete"},roles,recesses=recess,cut_areas=cut_areas)
np.testing.assert_allclose(cut_areas,[area],rtol=.002)
asset_kits = {row["kit"]:templates[row["kit"]] for row in placed}
view=read(HERE/"birge-entrance.json")
with old.open("rb") as handle:
    old_sha=file_digest(handle,"sha256").hexdigest()
place = package(surface,"Birge Hall - Compiler threshold verification",HERE,asset_kits,placed,[view],old_sha,
                collision_proxies={HOST:(np.eye(4),base_host)})
reopen=payload_geometry(place,lambda name:name in {APRON_NODE,"r02_c05_ground","r02_c06_ground"})
reopened_terrain=trimesh.util.concatenate(list(reopen.values()))
packed_grade=heights(reopened_terrain)
np.testing.assert_allclose(packed_grade,after,rtol=0,atol=4e-6)
probe=np.c_[np.linspace(.93,2.44,5),np.full(5,98.42-origin[1]+1.5)]
buildings,_=native_walls(place,{FEATURE},origin,source["meters_per_stud"])
packed_door=first_depth(buildings[FEATURE].apply_translation(-origin),frame,probe)
np.testing.assert_allclose(packed_door,np.full(5,-.35),rtol=0,atol=.03)
result={
    "source_native_sha256":old_sha,"native_readback":str(place),
    "apron_sweep_points":len(before),
    "apron_before_min_max_navd88_m":[float(before.min()),float(before.max())],
    "apron_after_min_max_navd88_m":[float(packed_grade.min()),float(packed_grade.max())],
    "connector_centerline_checked":len(offsets),
    "connector_centerline_max_delta_m":float(connector_delta.max()),
    "middle_aperture_ray_depth_m":packed_door.tolist(),
    "common_cutter_area_m2":area,
    "compiler_receipt":receipt,
}
write_json(HERE/"compiler-readback.json",result)
print(json.dumps(result,indent=2))
