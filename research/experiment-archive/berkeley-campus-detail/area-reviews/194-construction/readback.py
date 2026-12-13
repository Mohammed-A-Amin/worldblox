"""Measure the frozen Hillside 4 candidate and record the no-op hold."""
import hashlib
import json
from pathlib import Path
import shutil
from collections import Counter

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from benchmark_native import geometry_columns, load_place, once, read
from worldblox.grid import Grid


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


out = Path(__file__).resolve().parent
detail = out.parent.parent
base = detail / "ground-photo-campus-v20-verified"
baseline = once(base)
expected = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
assert digest(baseline) == expected
manifest_path = base / "Rebuilt/geometry/manifest.json"
manifest = read(manifest_path)
origin = np.array(manifest["assembled_origin_east_up_south_m"])
grid = Grid(manifest["bounds_wsen"])
target, = (f for f in manifest["features"] if f["id"] == "w24907719")
assert target["clipped_at_selection"]

map_path = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
map_sources = read(manifest_path.with_name("sources.json"))["map"]["responses_sha256"]
assert digest(map_path) in map_sources.values()
elements = read(map_path)["elements"]
nodes = {e["id"]: e for e in elements if e["type"] == "node"}
ways = {e["id"]: e for e in elements if e["type"] == "way"}


def way_points(way_id):
    return [grid.project(nodes[n]["lon"], nodes[n]["lat"]) for n in ways[way_id]["nodes"]]


footprint = Polygon(way_points(24907719))
within = footprint.intersection(grid.polygon)
assert 0 < within.area < footprint.area
map_readback = dict(
    footprint_area_m2=footprint.area,
    inside_area_m2=within.area,
    clipped_fraction=1 - within.area / footprint.area,
    north_of_scene_m=-footprint.bounds[1],
    nearby_ways={},
)
for way_id in (431122965, 109193445, 1163352422, 38939404):
    line = LineString(way_points(way_id))
    map_readback["nearby_ways"][f"w{way_id}"] = dict(
        tags=ways[way_id]["tags"],
        distance_from_footprint_m=line.distance(footprint),
        length_inside_scene_m=line.intersection(grid.polygon).length,
    )

payload, modules, blobs, _, _ = load_place(baseline)
scale = payload["metersPerStud"]
geometry = []
for info in payload["meshes"]:
    if "w24907719" in info["node"]:
        blob = blobs[info["key"]]
        positions = geometry_columns(info, blob)[0].reshape(-1, 3)
        grid_positions = (positions.astype(float) + info["center"]) * scale + origin
        geometry.append(dict(
            **info,
            bounds_grid_east_up_south_m=[grid_positions.min(0).tolist(), grid_positions.max(0).tolist()],
            blob_sha256=hashlib.sha256(blob).hexdigest(),
        ))
placements = [row for row in modules["modules"] if row.get("feature") == "w24907719"]
assert len(geometry) == 4 and len(placements) == 93

approach = Path("research/transfer/entrance-relief")
approach_start = read(approach / "foothill-path-ground.json")[0]["sites"][0]
approach_start["distance_to_osm_path_m"] = Point(approach_start["xy"]).distance(LineString(way_points(431122965)))
map_readback["foothill_circle_path_start"] = approach_start
map_readback["slope_map_registration"] = read(approach / "foothill-reference-fit.json")

walls = Path("research/berkeley/wall-observability")
ids = ("w24907719-e0002", "w24907719-e0006")


def records_for(path):
    obj = read(path)
    if isinstance(obj, dict):
        obj = obj["results"]
    if isinstance(obj, dict):
        return {k: obj[k] for k in ids if k in obj}
    return {row["id"]: row for row in obj if row["id"] in ids}


wall_records = {name: records_for(walls / f"{name}.json") for name in (
    "cross-flight", "primary_lidar-planes", "evaluation_only_lidar-planes"
)}
assert all(set(records) == set(ids) for records in wall_records.values())

patch = out / "Foothill Hillside 4 - V20 Hold.rbxlx"
shutil.copyfile(baseline, patch)
patch_sha256 = digest(patch)
assert patch_sha256 == expected == digest(baseline)
receipt = dict(
    status="candidate_hold",
    merge_eligible=False,
    tile=target["owner"],
    ways=[target["id"]],
    baseline_sha256=expected,
    merge_spec=dict(key="194-foothill-hillside-4-hold", baseline=str(baseline),
                    patch=str(patch), patch_sha256=patch_sha256, nodes="(?!)"),
    manifest=dict(path=str(manifest_path), bounds_wsen=grid.bounds,
                  origin_east_up_south_m=origin.tolist(), meters_per_stud=scale),
    map_readback=map_readback,
    packed_readback=dict(geometry=geometry, placement_count=len(placements),
                         placement_kits=dict(Counter(row["kit"] for row in placements)),
                         placements=placements, changed_nodes=[], changed_placements=[],
                         byte_identical_to_v20=True),
    wall_controls=wall_records,
    decision=(
        "Hold the courtyard gable/rail or colonnade and hold the west-wall offset. "
        "The dining-courtyard photos establish exterior form, and UC move-in guidance places the Building 4 "
        "Assembly Room next to Foothill Circle, but the photos do not assign the photographed bays, "
        "threshold and rails to identifiable in-bounds corners of this footprint. "
        "The west-side e0002 setback is a plausible geometric gap with a measured 2018 plane, "
        "but the 2021 flight provides no primary plane, and the 2018 fit does not pin down its end returns. "
        "The south-side e0006 candidate is weak or oblique in both flights."
    ),
    evidence_needed=(
        "A dated ground frame from the Foothill Circle footway with two identifiable Building 4 corners "
        "and the entry/rail in view, plus one threshold/landing height tie. A wall-only candidate needs "
        "a second view or survey locating the west wall and the two wall returns."
    ),
    sources=dict(
        frozen_osm=dict(path=str(map_path.resolve()), sha256=digest(map_path),
                        way="https://www.openstreetmap.org/way/24907719"),
        exact_photo_review=str((out.parent / "22/review.json").resolve()),
        local_area_review=str((out.parent / "03/review.json").resolve()),
        wall_protocol=str((walls / "protocol.json").resolve()),
        registered_slope_map=str(Path("build/foothill-platform-data/slope-map-registered.jpg").resolve()),
        path_heights=str((approach / "foothill-path-ground.json").resolve()),
        wall_control_directory=str(walls.resolve()),
        housing_courtyard="https://housing.berkeley.edu/explore-housing-options/residence-halls/foothill-unit-4/",
        student_life_courtyard="https://life.berkeley.edu/northside-study-spots/",
        building_4_location="https://housing.berkeley.edu/moving-in-and-out/undergraduate-student-move-in/undergraduate-student-move-in-parking-and-directions/",
    ),
    checks=[
        "SHA-256 of V20 before and after copying, and SHA-256 of the standalone copy",
        "Frozen OSM response digest checked against V20 sources.json",
        "Packed XML parsed with benchmark_native.load_place and target mesh buffers decoded",
        "Target placement transforms read directly from packed LocalFacadePlacements and FacadeBatches",
    ],
    limitations=[
        "The frozen north boundary cuts the footprint and excludes the mapped Hearst approach and private bridge.",
        "A photo of the complex alone cannot define a numbered facade, perspective scale or grade.",
        "No runtime or walking test was performed in Studio.",
    ],
)
(out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
print(json.dumps(map_readback, indent=2))
print(patch_sha256, "4 mesh nodes, 93 placements, 0 changes")
