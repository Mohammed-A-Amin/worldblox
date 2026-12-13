"""Read the Hesse Hall native host and survey without modifying the place."""
import base64
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path.cwd()), "research/berkeley/accuracy-pilot"]
from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, once, read

ROOT = Path("build/berkeley-campus-detail")
OUT = ROOT / "area-reviews/66"
BASE = ROOT / "ground-photo-campus-v2"
PLACE = once(BASE)
FEATURE = "w24025438"
EDGE = FEATURE + "-e0001"
edge_file = Path("build/wall-observability/edges.json")
edges = read(edge_file)
edge = edges["features"][EDGE]
axis, outward, start = (np.array(edge[key]) for key in ("axis", "outward", "start"))
origin = np.array(read(BASE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
native_modules = []
for (folder, *_), payload in streamed_values(PLACE, {"manifest", "LocalFacadePlacements", "FacadeBatches"}):
    content = json.loads(payload)
    if folder == "manifest":
        metadata = content
    else:
        modules = content["modules"] if folder == "LocalFacadePlacements" else content
        native_modules.extend(m for m in modules if FEATURE in m["feature"])

host = {m["key"]: m for m in metadata["meshes"] if FEATURE in m["node"]}
blobs = defaultdict(list)
for (_, key, chunk), payload in streamed_values(PLACE, {"Geometry"}, keys=host):
    blobs[key].append((chunk, payload))
scale = metadata["metersPerStud"]


def project(vertices):
    xz = vertices[..., [0, 2]] - start
    return np.stack((xz @ axis, xz @ outward, vertices[..., 1]), axis=-1)


host_report = {}
for key, info in host.items():
    blob = base64.b64decode("".join(data for _, data in sorted(blobs[key])), validate=True)
    local = (geometry_columns(info, blob)[0].astype(float) + info["center"]) * scale
    section = project(local + origin)
    normals = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    normal_dot = normals[:, [0, 2]] @ outward
    north = (np.abs(section[..., 1]) < 0.012).all(axis=1) & (abs(normal_dot) > 1e-7)
    host_report[key] = {
        "node": info["node"],
        "blob_sha256": hashlib.sha256(blob).hexdigest(),
        "triangles": len(local),
        "north_osm_plane_triangle_indices": np.flatnonzero(north).tolist(),
        "north_osm_plane_bounds_s_d_navd88_m": (
            [section[north].min(axis=(0, 1)).tolist(), section[north].max(axis=(0, 1)).tolist()]
            if north.any() else None
        ),
    }

photo_names = ["f04cc68e3e171d4127.jpg", "5da81ba9d2e146ae68.jpg"]
receipt = read(ROOT / "accessibility-photos/receipt.json")
for records in receipt.values():
    if isinstance(records, list) and any(isinstance(r, dict) and r.get("file") in photo_names for r in records):
        photos = [r for r in records if isinstance(r, dict) and r.get("file") in photo_names]
        break
third = ROOT / "photo-reference/8285db31135ea119.jpg"
photos.append({
    "file": str(third),
    "url": "https://www.berkeley.edu/wp-content/uploads/2024/04/hesse.jpg",
    "replay_image_sha256": "59d86a56a963e05368a851a7a57e857b94c4e359807f7103cc1cfeea192defde",
})
for photo in photos:
    p = Path(photo["file"])
    if not p.exists():
        p = ROOT / "accessibility-photos" / p
    photo["file"] = str(p)
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == photo["replay_image_sha256"]
    with Image.open(p) as im:
        exif = im.getexif()
        photo["capture_date_exif"] = exif.get_ifd(34665).get(36867)
        photo["size_px"] = list(im.size)

with np.load("build/wall-observability/primary_lidar.npz") as archive:
    points = archive[EDGE]
fit = read(Path("research/berkeley/wall-observability/primary_lidar-planes.json"))["results"][EDGE]
holdout = read(Path("research/berkeley/wall-observability/evaluation_only_lidar-planes.json"))["results"][EDGE]
s, d, elev, cls, first, order = points.T
physical_d = fit["offset_m"] + fit["slope"] * (s - fit["mid_m"])
fig = Image.new("RGB", (760, 260), "white")
pen = ImageDraw.Draw(fig)
pen.text((14, 7), "2021 survey | blue = within 0.15 m of fitted wall | gray = farther behind | orange = front", fill="black")
pen.rectangle((20, 26, 742, 227), outline="black")
for delta, color in [((-3, -0.15), "#888888"), ((0.15, 0.75), "#cd722e"), ((-0.15, 0.15), "#004a90")]:
    ok = (d - physical_d >= delta[0]) & (d - physical_d < delta[1]) & (elev >= 96) & (elev <= 106)
    for u, v in zip(s[ok], elev[ok]):
        pen.point((20 + round(float(u) * 20), 226 - round((float(v) - 96) * 20)), fill=color)
for tick in range(0, 37, 4):
    pen.text((20 + tick * 20, 231), str(tick), fill="black")
pen.text((542, 244), "Meters from west end of mapped wall", fill="black")
fig.save(OUT / "survey-wall-returns.png")

trace_rows = [
    {"signed_opening_bounds": [[263,143],[450,145],[437,504],[256,503]],
     "door_leaf_bounds": [[273,240],[441,241],[435,502],[257,503]],
     "transom_bounds": [[276,155],[440,160],[441,225],[273,225]],
     "surround_outline_with_inferred_bottom": [[215,43],[505,53],[495,515],[208,509]],
     "hall_lettering_bounds": [521,304,585,317],
     "east_bay_door_leaf_bounds": [[915,276],[1017,281],[1027,493],[925,495]]},
    {"signed_opening_bounds": [[553,113],[765,70],[772,559],[547,541]],
     "door_leaf_bounds_lower_right_clipped": [[561,223],[762,204],[772,559],[555,540]],
     "transom_bounds": [[565,125],[756,83],[759,194],[561,210]],
     "surround_visible_sides": [[[501,33],[491,541]],[[831,0],[850,559]]],
     "hall_lettering_bounds": [879,278,983,298],
     "west_bay_door_leaf_bounds": [[83,260],[182,250],[176,487],[72,491]],
     "open_wicket_visible_in_right_leaf": [[662,348],[704,345],[706,554],[662,546]]},
    {"signed_opening_bounds": [[118,43],[170,43],[172,143],[114,147]],
     "transom_bounds": [[123,49],[166,49],[167,69],[122,69]],
     "hall_lettering_bounds": [192,92,212,96]},
]
assert len(photos) == len(trace_rows)
for index, (photo, traces) in enumerate(zip(photos, trace_rows), 1):
    photo["pixel_traces_top_left_origin"] = traces
    with Image.open(photo["file"]) as im:
        overlay = im.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for label, vertices in traces.items():
        color = "#f7e74a" if "lettering" in label else "#34ffdc"
        if isinstance(vertices[0], int):
            draw.rectangle(tuple(vertices), outline=color, width=2)
        elif isinstance(vertices[0][0], list):
            for segment in vertices:
                draw.line([tuple(v) for v in segment], fill=color, width=2)
        else:
            draw.polygon([tuple(v) for v in vertices], outline=color, width=2)
    overlay.save(OUT / f"trace-{index}.png")

module_positions = project(np.array([m["xyz"] for m in native_modules]) + origin)
assert len(host_report) == 4
assert host_report["mesh_01235"]["north_osm_plane_triangle_indices"]
assert host_report["mesh_00062"]["north_osm_plane_triangle_indices"]
assert len(native_modules) == 29 and {m["wall"] for m in native_modules} == {"w24025438-0-1"}
assert np.all(np.abs(module_positions[:, 1]) < 0.5)
assert len(points) == fit["raw_points"] and holdout["status"] == "no_dominant_plane"

report = {
    "status": "evidence_only_no_geometry",
    "feature": FEATURE,
    "wall": edge,
    "photo_page": "https://odac.berkeley.edu/wayfinding/campus-buildings/hesse-hall",
    "photo_findings": [
        "Signed center bay: paired dark paneled leaves, glazed divided transom, pale block-pattern surround, and separate HESSE HALL lettering to the east.",
        "The north entrance is described as at grade by Berkeley; the open wicket in photo 2 corroborates the signed bay as the pedestrian entrance.",
        "The east service door has a lower head and lacks a visible transom in photo 1. The west large bay has its own transom in photo 2.",
    ],
    "geometry_decision": {
        "metric_opening_dimensions_and_station": None,
        "approved_removal_ids": [],
        "candidate_visual_suppression": "If registered later, select overlapping procedural modules on native wall w24025438-0-1 using the recorded placements; split the wall-finish skin locally to expose recessed geometry.",
        "unresolved": "Opening scale and station, relief depth and material, partly hidden lower surround, and the interior behind the wicket.",
        "placement_conflict": "Native wall skin and collision sit at d=0; the 2021 fitted wall is at d=-1.265 m at the edge midpoint. An additive patch at the surveyed wall would sit behind the native skin.",
    },
    "coordinate_contract": {
        "axes": "X east, Y up, Z south",
        "assembled_origin_east_up_south_m": origin.tolist(),
        "north_edge_origin_assembled_m": [start[0] - origin[0], start[1] - origin[2]],
        "origin_order": "edge origin uses X,Z; d is outward; s increases from west to east",
        "meters_per_stud": scale,
        "section_to_assembled": "X,Z = north_edge_origin_assembled_m + s*axis + d*outward; Y = NAVD88 elevation - 57",
    },
    "native_place": str(PLACE),
    "native_host": host_report,
    "native_module_counts_by_wall": dict(Counter(m["wall"] for m in native_modules)),
    "native_modules": native_modules,
    "native_module_anchor_s_d_navd88_m": module_positions.tolist(),
    "photos": photos,
    "survey": {
        "primary": {
            **edges["flights"]["primary_lidar"],
            "ept_url": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
        },
        "holdout": edges["flights"]["evaluation_only_lidar"],
        "primary_fit": {k: v for k, v in fit.items() if not k.startswith("occupied_1m")},
        "holdout_fit": holdout,
        "plot": "survey-wall-returns.png",
        "registration_limit": "The fitted plane and approximate vertical support do not provide uniquely matched horizontal endpoints or opening thresholds for the cropped photographs.",
    },
    "verification": {
        "photo_hashes_match_receipts": True,
        "native_geometry_decoded": len(host_report),
        "feature_module_count": len(native_modules),
        "primary_edge_rows": len(points),
        "geometry_emitted": False,
    },
}
(OUT / "review.json").write_text(json.dumps(report, indent=2) + "\n")
