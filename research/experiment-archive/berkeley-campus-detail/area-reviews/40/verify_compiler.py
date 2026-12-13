"""Run the actual preparation, recess planner and native packing for California Hall."""
import base64
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_native_walls import native_walls, read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from build_candidate import raw_mesh, holdout_score
from build_pilot import kits, package
from campus_kits import expand
from facade_detail import cut_openings, plan_recesses, recessed_kits
from ground_photo_facades import merge_photo_cut
from native_california_hall import FEATURE, WEST_WALL, prepare_california_hall
from photo_fit import EDGE, HERE, SURVEY
from realism_study import tint_shell
from worldblox.architectural_materials import refined_kit
from worldblox.export import write_json
from worldblox.grid import Grid

BUILD = Path("build/berkeley-campus-detail/ground-photo-final")
HOST = "r02_c04_w24024512_0_0_0_building"


def baseline_inputs(place):
    manifest = None
    placed = []
    for parts, item in streamed_values(place, {"manifest", "LocalFacadePlacements", "FacadeBatches"}):
        content = json.loads(item)
        if parts[0] == "manifest":
            manifest = content
            continue
        modules = content["modules"] if parts[0] == "LocalFacadePlacements" else content
        placed.extend(row for row in modules if row["wall"] == WEST_WALL)
    proxy, = (info for info in manifest["meshes"] if info["node"] == "Collision-" + HOST)
    streams = [(parts[-1], item) for parts, item in streamed_values(place, {"Geometry"}, keys={proxy["key"]})]
    blob = base64.b64decode("".join(item for _,item in sorted(streams)), validate=True)
    base = raw_mesh((geometry_columns(proxy,blob)[0] + proxy["center"]) * manifest["metersPerStud"])
    for row in placed:
        row["kit"] = row["kit"].removeprefix("Inset-")
    return base, placed


def main():
    base_place = once(BUILD)
    source = read_manifest(BUILD)
    base, placed = baseline_inputs(base_place)
    original_ids = {row["id"] for row in placed}
    scene = trimesh.Scene()
    scene.add_geometry(base, node_name=HOST, geom_name=HOST)
    origin = np.asarray(source["assembled_origin_east_up_south_m"])
    start = np.asarray(EDGE["start"])-origin[[0,2]]
    end = start+np.asarray(EDGE["axis"])*EDGE["length_m"]
    wall = dict(
        id=WEST_WALL, feature=FEATURE, tile="r02_c04", assembly_edge_m=[start,end],
        profile="stone_institutional",
    )
    templates = refined_kit(expand(kits(HERE/"test-assets"), art_directed=True))
    mouths = recessed_kits(templates)
    prefix, cuts, receipt = prepare_california_hall(scene, source, [wall], placed, templates, SURVEY, HERE)
    assert set(receipt["removed_module_ids"]) == original_ids-{row["id"] for row in placed}
    assert set(placed[0]) == {"id","kit","wall","feature","xyz","along","widthScale","heightScale","depthScale","tile"}
    tile = next(tile for tile in Grid(source["bounds_wsen"]).tiles() if tile.key=="r02_c04")
    sections = [(FEATURE,0,None,None,None,tile,base.triangles)]
    recesses, _, planned, older_mouths, _ = plan_recesses(
        placed, {WEST_WALL:wall}, sections, templates, mouths
    )
    merge_photo_cut(recesses[prefix],cuts)
    _, total_cut_area = cut_openings(base,np.eye(4),recesses[prefix])
    np.testing.assert_allclose(total_cut_area,planned+receipt["replaced_wall_m2"],rtol=.002)
    roles = {name:name.rsplit("_",1)[1] for name in scene.graph.nodes_geometry if "_ground_photo_" in name}
    cut_areas = []
    edited = tint_shell(scene,{HOST:"granite"},roles,recesses=recesses,cut_areas=cut_areas)
    np.testing.assert_allclose(cut_areas,[total_cut_area],rtol=.002)
    assets = {row["kit"]:templates[row["kit"]] for row in placed}
    view = read(HERE/"photo-fitted.json")
    with base_place.open("rb") as stream:
        source_sha = file_digest(stream,"sha256").hexdigest()
    native = package(
        edited, "California Hall - Compiler Window Verification", HERE, assets, placed, [view], source_sha,
        collision_proxies={HOST:(np.eye(4),base)},
    )
    packed,_ = native_walls(native,{FEATURE},origin,source["meters_per_stud"])
    before,_ = native_walls(base_place,{FEATURE},origin,source["meters_per_stud"])
    holdout = read(HERE/"photo-fit.json")["photos"]["commons-holdout"]
    first_depths = {
        name: holdout_score(cuts[0][0],meshes[FEATURE].apply_translation(-origin),holdout,origin).tolist()
        for name,meshes in (("before",before),("compiler",packed))
    }
    np.testing.assert_allclose(first_depths["compiler"],[-.22]*3,rtol=0,atol=.001)
    record = {
        "source_native_sha256": source_sha,
        "test_native": str(native),
        "older_recesses_preserved_by_common_plan":older_mouths,
        "original_west_modules":len(original_ids),
        "merged_replaced_wall_m2":total_cut_area,
        "before_and_after_independent_photo_rays":first_depths,
        "compiler_receipt":receipt,
    }
    write_json(HERE/"compiler-readback.json",record)
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
