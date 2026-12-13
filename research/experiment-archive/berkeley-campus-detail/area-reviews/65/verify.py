"""Build the Hertz Hall review from cached photos, native readback, and survey returns."""
import hashlib
import json
from pathlib import Path

import numpy as np

from worldblox.grid import Grid

here = Path(__file__).resolve().parent
base = here.parents[1]
host = json.loads((here / "host-readback.json").read_text())
manifest = json.loads(
    (base / "ground-photo-campus-v2/Rebuilt/geometry/manifest.json").read_text()
)
feature = next(item for item in manifest["features"] if item["id"] == "w24024671")
door = feature["pieces"][0]["mapped_doors"][0]
osm_path = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
elements = {
    (e["type"], e["id"]): e for e in json.loads(osm_path.read_text())["elements"]
}
grid = Grid(manifest["bounds_wsen"])
node_ids = [3182076384, 12198049646, 3182076385]
coordinates = [
    [elements["node", i]["lon"], elements["node", i]["lat"]] for i in node_ids
]
start, anchor, end = np.asarray([grid.project(*xy) for xy in coordinates])
axis = (end - start) / np.linalg.norm(end - start)
outward = np.array([-axis[1], axis[0]])
assert np.linalg.norm(anchor - door["east_south_m"]) < 0.001
assert abs((anchor - start) @ outward) < 0.004

edges_path = Path("build/wall-observability/edges.json")
edges = json.loads(edges_path.read_text())["features"]
long_edges = {}
for key, edge in edges.items():
    if edge["feature"] != feature["id"]:
        continue
    delta = anchor - edge["start"]
    station = float(delta @ edge["axis"])
    depth = float(delta @ edge["outward"])
    assert not (0 <= station <= edge["length_m"] and abs(depth) < .15)
    long_edges[key] = dict(station_m=station, depth_m=depth, length_m=edge["length_m"])

photo_traces = {
    "544049f33e139870aa.jpg": {
        "covered_entrance_visible_span_px": [[475, 343], [656, 414]],
        "observation": "Wide south exterior view. Trees interrupt canopy and bay extents.",
    },
    "ac4e672e6fe27c8f46.jpg": {
        "visible_outer_soffit_edge_px": [[371, 117], [495, 47]],
        "visible_pier_edges_px": [[[479, 141], [481, 270]], [[551, 120], [552, 282]]],
        "observation": "Oblique approach confirms projecting soffit, piers and brick paving.",
    },
    "0a02a5ff3765811acf.jpg": {
        "fully_visible_left_pair_frame_px_clockwise": [[289, 87], [420, 65], [420, 358], [290, 344]],
        "right_bank_visible_bounds_px": [[499, 0], [817, 408]],
        "observation": "Left pair has glazed upper lights and opaque lower panels. Larger right bank is cropped and partly hidden by the foreground pier. Official caption identifies three sets.",
    },
}
for photo in host["photos"]:
    digest = hashlib.sha256((base / "accessibility-photos" / photo["file"]).read_bytes())
    assert digest.hexdigest() == photo["replay_image_sha256"]
    photo.update(photo_traces[photo["file"]])
assert {p["file"] for p in host["photos"]} == set(photo_traces)

mesh = next(item for item in host["meshes"] if item["part"]["key"] == "mesh_03825")
points = np.load(here / "mesh_03825.npy")
assert points.shape == (mesh["part"]["faces"], 3, 3)
assert np.allclose(points.min(axis=(0, 1)), mesh["min"], atol=1e-5)
delta = points[:, :, [0, 2]] - anchor
door_bounds = {
    key: [float(x.min()), float(x.max())]
    for key, x in (("station_m", delta @ axis), ("elevation_m", points[:, :, 1]), ("outward_m", delta @ outward))
}
assert abs(np.ptp(door_bounds["station_m"]) - 1.09) < .003

surveys = {}
for name in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
    hits = np.load(here / f"{name}.npy")
    delta = hits[:, :2] - anchor
    station = delta @ axis
    depth = delta @ outward
    z = hits[:, 2]
    central = abs(station) < .55
    under = central & (depth >= 0) & (depth < 1.2) & (z >= 98.4) & (z < 101.3)
    overhead = central & (z >= 102.75) & (z < 103.45)
    samples = []
    for lo, hi in [(0, 1), (3, 4), (7, 8), (12, 13)]:
        band = z[overhead & (depth >= lo) & (depth < hi)]
        samples.append(dict(outward_interval_m=[lo, hi], count=len(band),
                            median_elevation_m=float(np.median(band)) if len(band) else None))
    assert not under.any()
    surveys[name] = dict(
        source=f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{name}/ept.json",
        cached_returns=len(hits),
        columns=["east_m", "south_m", "elevation_m", "return_number", "number_of_returns", "point_source_id", "gps_time"],
        point_source_ids=sorted(set(hits[:, 5].astype(int).tolist())),
        door_height_box_returns=int(under.sum()),
        overhead_search_slices=samples,
    )
assert all(row["count"] >= 25 for row in surveys["CA_AlamedaCo_3_2021"]["overhead_search_slices"])

threshold = door["threshold_elevation_m"]
origin = np.asarray(host["origin"])
report = dict(
    status="evidence_only",
    feature=feature["id"],
    disposition="No metric geometry release. Both surveys miss the door-height box, and the overhead layer persists beyond 12 m outward without isolating the photographed soffit edge or its underside.",
    photos=host["photos"],
    transform=dict(
        axis_definitions="Anchor is the mapped door sill. Station increases south along the recessed wall chord and outward points west. Absolute elevation is up. For native studs convert east/up/south absolute metres by subtracting the assembled origin then dividing by meters_per_stud.",
        osm_way_url="https://www.openstreetmap.org/way/24024671",
        osm_door_url="https://www.openstreetmap.org/node/12198049646",
        osm_cache=str(osm_path),
        short_run_osm_node_ids=node_ids,
        short_run_lon_lat=coordinates,
        short_run_start_end_east_south_m=[start.tolist(), end.tolist()],
        short_run_chord_length_m=float(np.linalg.norm(end - start)),
        wall_observability_index=str(edges_path),
        indexed_long_edge_checks=long_edges,
        anchor_east_up_south_m=[*anchor[:1], threshold, anchor[1]],
        anchor_native_studs=((np.array([anchor[0], threshold, anchor[1]]) - origin) / host["scale"]).tolist(),
        station_in_east_south=axis.tolist(),
        outward_in_east_south=outward.tolist(),
        native_assembled_origin_east_up_south_m=host["origin"],
        meters_per_stud=host["scale"],
        native_place=host["host"],
    ),
    existing_door=dict(osm_manifest=door, wall_frame_bounds=door_bounds, native_mesh=mesh),
    potential_suppression=dict(
        applies_to_this_review=False,
        replacement_target=mesh["part"]["key"],
        shell_host="mesh_03824",
        collision_host="mesh_00160",
        note="A verified door-bank replacement would supersede the generic door mesh. Check exact intersections with the wall finish and any procedural trims first. Leave collision in place unless an explicitly verified walkable opening requires a change.",
    ),
    survey_checks=surveys,
    remaining_unknowns=[
        "Which leaf, door pair or bay the OSM surveyor intended as the anchor.",
        "Metric widths, spacing, head heights and door recess depths.",
        "Outer soffit edge position, underside elevation and thickness, pier footprints, and hidden outer bay extents.",
        "Exact campus photo capture dates. The three cached derivatives have no EXIF capture timestamp.",
    ],
    verifier="verify.py",
)
assert all(p["exif_capture"] is None for p in report["photos"])
(here / "review.json").write_text(json.dumps(report, indent=2) + "\n")
print(f"PASS: three photo hashes, {len(long_edges)} long-edge exclusions, short-run anchor, and 48 native door triangles.")
for name, data in surveys.items():
    print(f"{name}: {data['cached_returns']} returns, {data['door_height_box_returns']} inside door-height box.")
print("Disposition: source and photo traces only. Metric geometry gate failed.")
