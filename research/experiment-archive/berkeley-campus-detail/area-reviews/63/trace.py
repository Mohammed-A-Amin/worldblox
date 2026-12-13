"""Read back the Chou host and preserve reference-only photo traces."""
import ast
import base64
from hashlib import file_digest, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path("build/berkeley-campus-detail")
OUT = ROOT / "area-reviews/63"
V2 = ROOT / "ground-photo-campus-v2"
SURVEY = Path("build/wall-observability")
BENCHMARK = Path("research/berkeley/accuracy-pilot/benchmark_native.py")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


# Load the existing offline readers without importing the full compiler.
reader = ast.parse(BENCHMARK.read_text())
reader.body = [
    node for node in reader.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {"children_by_name", "geometry_columns"}
]
exec(compile(reader, str(BENCHMARK), "exec"))

geo = V2 / "Rebuilt/geometry"
manifest = read(geo / "manifest.json")
sources = read(geo / "sources.json")
origin = np.array(manifest["assembled_origin_east_up_south_m"])
scale = manifest["meters_per_stud"]
edge_data = read(SURVEY / "edges.json")
edge_ids = ["w431329214-e0001", "w431329214-e0003"]
edges = {key: edge_data["features"][key] for key in edge_ids}
assert edge_data["map"] == sources["map"]["responses_sha256"]
assert digest(SURVEY / "edges.json") == manifest["wall_observations"]["edge_index_sha256"]
place, = V2.glob("Roblox Studio/**/*.rbxlx")
workspace = children_by_name(ET.parse(place).getroot())
package = children_by_name(children_by_name(workspace["ReplicatedStorage"])["WorldbloxPreview"])
geometry = children_by_name(package["Geometry"])


def value(item):
    return json.loads(item.findtext('Properties/string[@name="Value"]'))


nodes = []
for row in value(package["manifest"])["meshes"]:
    if "w431329214" not in row["node"]:
        continue
    chunks = children_by_name(geometry[row["key"]])
    blob = base64.b64decode("".join(
        item.findtext('Properties/string[@name="Value"]') for _, item in sorted(chunks.items())
    ), validate=True)
    xyz = geometry_columns(row, blob)[0] * scale + np.array(row["center"]) * scale + origin
    matches = {}
    for key, edge in edges.items():
        delta = xyz[:, :, [0, 2]] - edge["start"]
        depth = delta @ edge["outward"]
        station = delta @ edge["axis"]
        on_wall = ((abs(depth) < .01) & (station >= -.01) & (station <= edge["length_m"] + .01)).all(axis=1)
        if on_wall.any():
            matches[key] = {
                "triangle_count": int(on_wall.sum()),
                "station_range_m": [float(station[on_wall].min()), float(station[on_wall].max())],
                "maximum_plane_residual_m": float(abs(depth[on_wall]).max()),
                "elevation_range_navd88_m": [float(xyz[on_wall, :, 1].min()), float(xyz[on_wall, :, 1].max())],
            }
    nodes.append({
        "node": row["node"], "key": row["key"], "faces": row["faces"],
        "decoded_payload_sha256": sha256(blob).hexdigest(),
        "on_candidate_wall": matches,
    })

placements = value(package["LocalFacadePlacements"])["modules"]
for batch in children_by_name(package["FacadeBatches"]).values():
    placements.extend(value(batch))
modules = []
for item in placements:
    if item["feature"] != "w431329214":
        continue
    xy = np.array(item["xyz"])[[0, 2]] + origin[[0, 2]]
    edge = edges[edge_ids[0]]
    delta = xy - edge["start"]
    station = float(delta @ np.array(edge["axis"]))
    depth = float(delta @ np.array(edge["outward"]))
    if item["wall"] == "w431329214-0-1":
        modules.append({**item, "candidate_station_m": station, "candidate_depth_m": depth})

survey = {}
for flight in ("primary_lidar", "evaluation_only_lidar"):
    path = SURVEY / f"{flight}.npz"
    flight_data = edge_data["flights"][flight]
    assert digest(path) == flight_data["cropped_sha256"]
    assert flight_data["snapshot_manifest_sha256"] == sources["survey"][flight]["snapshot_manifest_sha256"]
    survey[flight] = {"dataset": flight_data["dataset"], "path": str(path), "edges": {}}
    with np.load(path, allow_pickle=False) as data:
        for key in edges:
            points = data[key]
            ground = points[(points[:, 3] == 2) & (points[:, 1] > 0)]
            lower = points[(abs(points[:, 1]) < .3) & (points[:, 2] < 115) & (points[:, 3] != 2)]
            survey[flight]["edges"][key] = {
                "crop_points": len(points),
                "station_range_m": [float(points[:, 0].min()), float(points[:, 0].max())],
                "positive_depth_ground_elevation_quantiles_navd88_m": np.quantile(ground[:, 2], [.1, .5, .9]).tolist(),
                "non_ground_within_0_3m_of_plane_below_115m": lower[:, :4].tolist(),
            }

receipt = ROOT / "accessibility-photos/receipt.json"
def entries(value):
    if isinstance(value, dict):
        if "file" in value and "url" in value:
            yield value
        for child in value.values():
            yield from entries(child)
    elif isinstance(value, list):
        for child in value:
            yield from entries(child)


traces = {
    "1aed0579d93564f278.jpg": {
        "view": "South entrance close-up",
        "pixel_polylines": {
            "door_bank_visible_outline": [[411, 173], [899, 88], [900, 542], [409, 479], [411, 173]],
            "double_leaf_visual_outline": [[664, 136], [894, 97], [897, 540], [665, 515], [664, 136]],
            "louver_bank_lower_rail": [[355, 174], [565, 135], [912, 69]],
            "louver_bank_left_end": [[355, 65], [355, 177]],
            "louver_bank_intermediate_support": [[565, 0], [566, 137]],
            "concrete_pier_left_edge": [[293, 67], [285, 431]],
            "concrete_pier_right_edge": [[912, 0], [922, 559]],
        },
        "occlusion": "Louver upper envelope runs out of frame. Planter and railing hide the toe of the left bay. Visible glass includes reflections."
    },
    "5e22252c28ae59447a.jpg": {
        "view": "South elevation context",
        "pixel_polylines": {
            "main_elevation_return_edge": [[428, 29], [421, 368]],
            "ground_story_canopy_outer_edge": [[288, 388], [488, 376], [709, 367], [952, 348]],
            "central_right_ground_louver_outline": [[650, 397], [843, 392], [848, 419], [652, 423], [650, 397]],
            "central_upper_louver_outline": [[534, 230], [624, 222], [626, 300], [535, 308], [534, 230]],
        },
        "occlusion": "Left vegetation and right foreground roof hide elevation endpoints. Tree branches and occupied seating obscure lower glazing and pier bases."
    },
}
photos = []
for row in entries(read(receipt)):
    if row["file"] not in traces:
        continue
    path = receipt.parent / row["file"]
    assert digest(path) == row["replay_image_sha256"]
    with Image.open(path) as photo:
        assert list(photo.size) == row["size_px"]
        assert not any(photo.getexif().get_ifd(34665).get(tag) for tag in (36867, 36868))
        for line in traces[row["file"]]["pixel_polylines"].values():
            assert all(0 <= x < photo.width and 0 <= y < photo.height for x, y in line)
    photos.append({
        **row, "path": str(path), "capture_date": None, **traces[row["file"]],
    })
assert len(photos) == len(traces)
assert any(n["key"] == "mesh_03070" and n["on_candidate_wall"][edge_ids[0]]["triangle_count"] == 348 for n in nodes)

report = {
    "feature": "w431329214",
    "decision": "photo_trace_only",
    "placement_status": "South elevation confirmed by both photos. Candidate edge e0001 is confirmed on the native shell. The photographed door and louver bay have no verified station, height or setback in that wall frame.",
    "scope": "Horizontal metal louvers above the south-entry glazing and doors.",
    "photo_trace_coordinate_system": "Hand-picked visible landmarks in uncropped cached-image coordinates, x right and y down. These are image measurements, with approximate picks at shadows/occlusions.",
    "photos": photos,
    "survey_metadata_urls": {
        "primary": sources["survey"]["primary_metadata"],
        "independent": sources["survey"]["reference_metadata"],
    },
    "survey": survey,
    "survey_threshold_note": "115 m NAVD88 and ±0.30 m depth are diagnostic cuts for the lower wall. Survey crops omit the first and last 2 m of each edge, and screened or recessed surfaces may sit outside the tested plane.",
    "candidate_edges": edges,
    "assembled_origin_east_up_south_m": origin.tolist(),
    "meters_per_stud": scale,
    "candidate_transform": "E,S = start + station*axis + depth*outward. World studs = ([E, NAVD88 elevation, S] - assembled_origin)/meters_per_stud.",
    "dimensions": {
        "host_candidate_length_m": edges[edge_ids[0]]["length_m"],
        "screen_width_height_depth_m": None,
        "door_station_width_height_m": None,
    },
    "native_place": str(place),
    "native_nodes": nodes,
    "native_candidate_wall_procedural_placements": modules,
    "existing_entry_prior": "facade-w431329214-0-1-2-0 is an Inset-GlassEntry aligned to approach way w1011346165 at station 6.866 m. This is a native procedural prior; the photo trace does not establish where its door jambs or louvers lie.",
    "suppress": [],
    "suppression_gate": "Once a bay footprint is verified, clip only overlapping visual triangles of mesh_03070 and any overlapping Chou procedural instances. The collision proxy, floor and roof remain outside that edit.",
    "reason": "The two ends of the photographed entry bank cannot be tied to two known wall stations. Neither cropped survey provides a coherent set of lower wall points near the candidate plane. A footprint wall length alone cannot resolve the recessed screen and doorway poses.",
    "missing": ["Metric registration of at least two shared horizontal landmarks and one vertical reference", "Louver mounting depth and blade section", "Exact threshold and wall visual suppression footprint"],
    "verification": {
        "executed": "trace.py from repository root",
        "checks": ["Photo SHA256, dimensions, EXIF date absence and trace bounds", "Native XML decoding and per-candidate wall triangle tests", "OSM snapshot match, edge-index SHA256, both crop SHA256 and both flight snapshots"],
        "runtime": "Offline native readback. No mesh candidate or Roblox Studio session.",
    },
}
(OUT / "review.json").write_text(json.dumps(report, indent=2) + "\n")
print(f"Verified {len(photos)} photo traces and {len(nodes)} native nodes; {len(modules)} candidate-wall facade placements.")
