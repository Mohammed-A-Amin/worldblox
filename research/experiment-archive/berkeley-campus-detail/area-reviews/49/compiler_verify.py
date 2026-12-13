"""Check the exact latest Hearst host, legacy kit placement, and native readback."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_native_walls import read_manifest
from benchmark_native import once, read
from build_pilot import kits, package
from campus_kits import expand
from candidate import decode, hit_depth, local, mesh, openings, place_modules, transformed, world
from facade_detail import cut_openings, plan_recesses, recessed_kits
from ground_photo_facades import merge_photo_cut
from measure import HERE, ORIGIN, WIDTH
from native_hearst_mining_front import FEATURE, HOST, WALLS, prepare_hearst_mining_front
from realism_study import tint_shell
from worldblox.architectural_materials import refined_kit
from worldblox.export import write_json
from worldblox.grid import Grid

BUILD = HERE.parent.parent / "ground-photo-campus-v2"
SURVEY = Path("build/wall-observability")
src = once(BUILD)
manifest = read_manifest(BUILD)
source_sha = None
with src.open("rb") as stream:
    source_sha = file_digest(stream, "sha256").hexdigest()

inventory = read(SURVEY/"edges.json")["features"]
only_native = lambda name: FEATURE in name and not name.startswith("Kit-")
stock = decode(src, only_native)
collision_name = "Collision-" + HOST
assert collision_name in stock
scene = trimesh.Scene()
parent = mesh(stock[collision_name])
scene.add_geometry(parent,node_name=HOST,geom_name=HOST)
rows = place_modules(src)
templates = refined_kit(expand(kits(HERE/"compiler-assets"),art_directed=True))
mouth_kits = recessed_kits(templates)
by_wall = {}
for row in rows:
    wall_id = row["wall"]
    if wall_id in by_wall:
        continue
    if wall_id in WALLS:
        edge = inventory[WALLS[wall_id]]
    else:
        q = np.asarray(row["xyz"])[[0,2]] + ORIGIN[[0,2]]
        edges = [entry for entry in inventory.values() if entry["feature"]==FEATURE
                 and np.dot(row["along"],entry["axis"]) > .99998]
        if not edges:
            continue
        edge = min(edges,key=lambda entry:abs((q-entry["start"])@np.asarray(entry["outward"])))
    start=np.asarray(edge["start"])-ORIGIN[[0,2]]
    end=start+edge["length_m"]*np.asarray(edge["axis"])
    by_wall[wall_id] = {
        "id":wall_id,"feature":FEATURE,"tile":"r00_c05","assembly_edge_m":[start,end],"profile":"stone_institutional",
    }
print("walls live", sorted(by_wall), flush=True)
before_rows = [row.copy() for row in rows]
for row in rows:
    row["kit"] = row["kit"].removeprefix("Inset-")
rows = [row for row in rows if row["wall"] in by_wall]
prefix, cutters, receipt = prepare_hearst_mining_front(scene,manifest,by_wall.values(),rows,templates,SURVEY,HERE)
tile = next(tile for tile in Grid(manifest["bounds_wsen"]).tiles() if tile.key=="r00_c05")
sections = [(FEATURE,0,None,None,None,tile,parent.triangles)]
recesses,_,base_area,_,_ = plan_recesses(rows,by_wall,sections,templates,mouth_kits)
for cut in cutters:
    merge_photo_cut(recesses[prefix],[cut])
_,area = cut_openings(parent,np.eye(4),recesses[prefix])
np.testing.assert_allclose(area,base_area+receipt["replaced_wall_m2"],rtol=.002)
cut_areas = []
surface = tint_shell(scene,{HOST:"granite"}, {},recesses=recesses,cut_areas=cut_areas)
np.testing.assert_allclose(cut_areas,[area],rtol=.002)
asset_kits = {row["kit"]:templates[row["kit"]] for row in rows}
view = {"id":"Hearst Mining south entrance","eye":(world([[WIDTH/2,51.5]],21)[0]/.28).tolist(),
        "target":(world([[WIDTH/2,55]],0)[0]/.28).tolist()}
output = HERE/"compiler-verification"
output.mkdir(exist_ok=True)
native = package(surface,"Hearst Mining - Compiler entrance verification",output,asset_kits,rows,[view],source_sha,
                 collision_proxies={HOST:(np.eye(4),parent)})
combo = decode(native, lambda name:only_native(name) or name.startswith("Kit-"))
before_kit_names = {"Kit-"+row["kit"] for row in before_rows}
before_kit = decode(src,lambda name:name in before_kit_names)
before_triangles=[item[:,:,:3] for name,item in stock.items() if name!=collision_name]
before_triangles.extend(transformed(before_kit["Kit-"+row["kit"]],row) for row in before_rows)
after_triangles=[item[:,:,:3] for name,item in combo.items() if name!=collision_name and not name.startswith("Kit-")]
after_triangles.extend(transformed(combo["Kit-"+row["kit"]],row) for row in rows)
source_proxy = stock[collision_name][:,:,:3]
new_proxy = combo[collision_name][:,:,:3]
np.testing.assert_allclose(source_proxy,new_proxy,rtol=0,atol=3e-6)
mouths = openings()
open_eyes = np.array([[mouth.representative_point().x,56.64] for mouth in mouths])
before_at_mouth = hit_depth(before_triangles,open_eyes)
after_at_mouth = hit_depth(after_triangles,open_eyes)
assert np.all(after_at_mouth < -.69)
# Both preserved outer returns and the visual bottom/top seams must remain covered.
near_seams = np.asarray([(s,y) for s in np.linspace(.08,WIDTH-.08,83)
                         for y in [49.924,49.936,60.994,61.006]])
near_returns = np.asarray([(s,y) for s in [-.10,-.045,.045,.10,WIDTH-.1,WIDTH-.045,WIDTH+.045,WIDTH+.1]
                           for y in np.linspace(50.40,60.55,22)])
seam_before,seam_after=[hit_depth(t,near_seams) for t in (before_triangles,after_triangles)]
assert np.isfinite(seam_after[np.isfinite(seam_before)]).all()
side_before,side_after=[hit_depth(t,near_returns) for t in (before_triangles,after_triangles)]
assert np.count_nonzero(np.isfinite(side_after)) >= np.count_nonzero(np.isfinite(side_before))
patch = {name:item[:,:,:3] for name,item in combo.items() if "_ground_photo_" in name}
meta = read(native.with_name("conversion.json"))
assert all(not part["walkable"] and not part.get("collisionProxy") for part in meta["meshes"] if part["node"] in patch)
assert {part["node"] for part in meta["meshes"] if part.get("collisionProxy")} == {collision_name}
outside_rows = {row["id"] for row in before_rows if row["wall"] not in by_wall}
assert not outside_rows & set(receipt["removed_module_ids"])

pedestrian_coordinates = np.concatenate([
    candidate.reshape(-1,3)[local(candidate.reshape(-1,3))[:,1] < 52.34] for candidate in patch.values()
])
bend = float((read(HERE/"review.json")["assembly_frame"]["mid"]-world([[0,0]])[0,[0,2]])@
             ((world([[WIDTH,0]])[0,[0,2]]-world([[0,0]])[0,[0,2]])/WIDTH))
bend_offset = float(local(np.array([[82.3366,0.,-266.7076]]))[0,2])
locs = local(pedestrian_coordinates)
relative = locs[:,2] - np.interp(locs[:,0],[0,bend,WIDTH],[0,bend_offset,0])
assert relative.max() < .047
report = {
    "source_native_sha256":source_sha,
    "native":str(native),
    "maximum_collision_coordinate_delta_m":float(abs(source_proxy-new_proxy).max()),
    "opening_before_depth_m":before_at_mouth.tolist(),
    "opening_after_depth_m":after_at_mouth.tolist(),
    "native_seam_samples":len(near_seams),
    "finite_seam_samples_before_after":[int(np.isfinite(side).sum()) for side in (seam_before,seam_after)],
    "native_outer_return_samples":len(near_returns),
    "finite_return_samples_before_after":[int(np.isfinite(side).sum()) for side in (side_before,side_after)],
    "addition_maximum_protrusion_at_entry_height_m":float(relative.max()),
    "remaining_original_procedural_placements_in_compiled_test":len(rows),
    "outside_registry_placements_not_resimulated_in_test":len(outside_rows),
    "scope_meshes_non_colliding":True,
    "source_building_proxy_retained":True,
    "combined_cut_area_m2":area,
    "compiler_receipt":receipt,
}
write_json(HERE/"compiler-readback.json",report)
print(json.dumps(report,indent=2))
