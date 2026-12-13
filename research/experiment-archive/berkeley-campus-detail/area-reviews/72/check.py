"""Replay two ground-photo traces and probe the shipped wall in metric coordinates."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

root = Path.cwd()
build = root / "build/berkeley-campus-detail"
out = Path(__file__).parent
native = build / "ground-photo-campus-v3-verified"
old = root / "research/transfer/north-wall"
street = root / "build/north-gate-street"

def read(path):
    return json.loads(path.read_text())

def children(item):
    return {node.findtext('Properties/string[@name="Name"]'): node for node in item.findall("Item")}

def value(item):
    return item.findtext('Properties/string[@name="Value"]')

manifest = read(native / "Rebuilt/geometry/manifest.json")
origin = np.array(manifest["assembled_origin_east_up_south_m"])
edge = read(root / "build/wall-observability/edges.json")["features"]["w24025048-e0015"]
start, axis, outward = (np.array(edge[key]) for key in ("start", "axis", "outward"))
place, = native.glob("Roblox Studio/**/*.rbxlx")
preview = children(children(children(ET.parse(place).getroot())["ReplicatedStorage"])["WorldbloxPreview"])
metadata = json.loads(value(preview["manifest"]))
decode = ast.parse((root / "research/berkeley/accuracy-pilot/benchmark_native.py").read_text())
function = next(node for node in decode.body if isinstance(node, ast.FunctionDef) and node.name == "geometry_columns")
scope = {"np": np}
exec(compile(ast.Module(body=[function], type_ignores=[]), "<existing decoder>", "exec"), scope)
geometry_columns = scope["geometry_columns"]
layout = read(old / "studio-layout.json")
gps = read(old / "studio-placement.json")["possible_placements"][0]
stations = [layout["center_station"] + layout["width"] * t for t in (-.375, -.125, .125, .375)]
probe_points = {
    "older_trial_midheight": [(s, layout["head"] - layout["height"] / 2) for s in stations],
    "older_trial_head": [(s, layout["head"] - 0.02) for s in stations],
    "gps_head": list(zip(gps["head_stations_m"], gps["head_elevations_m"])),
}
geometry = children(preview["Geometry"])
hosts = {}
for info in metadata["meshes"]:
    if edge["feature"] not in info["node"]:
        continue
    key = info["key"]
    blob = base64.b64decode("".join(value(chunk) for _, chunk in sorted(children(geometry[key]).items())), validate=True)
    triangles = (geometry_columns(info, blob)[0].astype(float) + info["center"]) * metadata["metersPerStud"] + origin
    dxz = triangles[..., [0, 2]] - start
    section = np.stack((dxz @ axis, dxz @ outward, triangles[..., 1]), axis=-1)
    on_plane = (abs(section[..., 1]) < .012).all(axis=1)
    hits = {}
    for name, points in probe_points.items():
        depths = []
        for s, height in points:
            intersections = []
            for triangle in section:
                a, b, c = triangle[:, [0, 2]]
                basis = np.column_stack((b-a, c-a))
                if abs(np.linalg.det(basis)) < 1e-9:
                    continue
                u, v = np.linalg.solve(basis, [s, height] - a)
                if min(u, v, 1-u-v) >= -1e-7:
                    intersections.append(float(triangle[0, 1] + u*(triangle[1, 1]-triangle[0, 1]) + v*(triangle[2, 1]-triangle[0, 1])))
            depths.append(round(max(intersections), 5) if intersections else None)
        hits[name] = depths
    faces = section[on_plane]
    hosts[key] = {
        "node": info["node"], "sha256": hashlib.sha256(blob).hexdigest(),
        "triangles": len(triangles), "on_mapped_plane_triangles": np.flatnonzero(on_plane).tolist(),
        "on_mapped_plane_bounds_station_depth_elevation_m": [faces.min(axis=(0,1)).tolist(), faces.max(axis=(0,1)).tolist()] if len(faces) else None,
        "outward_first_hit_depth_m": hits,
    }
modules = json.loads(value(preview["LocalFacadePlacements"]))["modules"]
if "FacadeBatches" in preview:
    for batch in children(preview["FacadeBatches"]).values():
        modules.extend(json.loads(value(batch)))
modules = [m for m in modules if edge["feature"] in m["feature"]]
marks = next(node for node in ast.parse((old/"studio_grid.py").read_text()).body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "panels")
photos = []
receipts = {x["id"]: x for x in read(street/"retrieval.json") + read(street/"neighbors.json")}
for assignment, offset in zip(marks.value.values, ((2400,300),(2750,0))):
    image_id = next(key.value for key, node in zip(marks.value.keys, marks.value.values) if node is assignment)
    data = {k.arg: ast.literal_eval(k.value) for k in assignment.keywords}
    source = street / "stereo/images" / (image_id+".jpg")
    receipt = receipts[image_id]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["sha256"]
    rows = {key:(np.array(data[key])/2+offset).tolist() for key in ("head","transom","lower","sill")}
    with Image.open(source) as raw:
        points = np.concatenate(list(rows.values()))
        xy0 = np.floor(points.min(axis=0) - 24).astype(int)
        xy1 = np.ceil(points.max(axis=0) + 24).astype(int)
        crop = raw.crop((*xy0,*xy1)).resize(tuple(3*(xy1-xy0)))
        pen = ImageDraw.Draw(crop)
        for key,color in zip(rows, ("#63e7ff","#ffb249","#98fa86","#f9a1ff")):
            coords = [tuple(3*(np.array(pt)-xy0)) for pt in rows[key]]
            pen.line(coords, fill=color, width=2)
            for x,y in coords:
                pen.ellipse((x-3,y-3,x+3,y+3), fill=color)
        for head,rail in zip(rows["head"],rows["transom"]):
            pen.line([tuple(3*(np.array(pt)-xy0)) for pt in (head,rail)], fill="#eeeeee", width=2)
        crop.save(out/("trace-"+image_id+".png"))
    photos.append({"id":image_id,"metadata_url":receipt["metadata_url"],"image_url":receipt["original"],
                   "sha256":receipt["sha256"],"dimensions_px":receipt["size_px"],
                   "source_cache":str(source.relative_to(root)), "capture_date":"2018-11-16",
                   "trace_native_pixels":rows,"sill_columns":data["sill_columns"],"lower_columns":data["lower_columns"]})
report = {"edge":edge,"assembled_origin_east_up_south_m":origin.tolist(),"meters_per_stud":metadata["metersPerStud"],
          "native_place":str(place.relative_to(root)),"native_geometry":hosts,"native_modules":modules,
          "probe_station_elevation_m":probe_points,"ground_photos":photos}
(out/"local-metric-check.json").write_text(json.dumps(report,indent=2)+"\n")
