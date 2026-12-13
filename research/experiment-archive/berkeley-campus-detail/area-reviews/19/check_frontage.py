"""Read only the target native triangles, then grade the east-frontage overlay."""
import base64
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from audit_native_walls import wall_errors
from benchmark_native import geometry_columns

DETAIL = Path("build/berkeley-campus-detail")
AREA = Path(__file__).resolve().parent
BUILD = Path("build/berkeley-native-p516")
OVERLAY = DETAIL / "art-practice"
OBS = Path("build/wall-observability")
TARGET = "w24025043"
EDGE = TARGET + "-e0013"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def walk_items(path):
    stack = []
    for event, item in ET.iterparse(path, events=("start", "end")):
        if item.tag != "Item":
            continue
        if event == "start":
            stack.append(item)
            continue
        yield item, stack[:-1]
        stack.pop()
        if stack:
            stack[-1].remove(item)
        item.clear()


def prop(item, name):
    return item.findtext(f'Properties/string[@name="{name}"]')


def metadata(path):
    batches = []
    for item, parents in walk_items(path):
        name = prop(item, "Name")
        if name == "manifest" and parents and prop(parents[-1], "Name") == "WorldbloxPreview":
            manifest = json.loads(prop(item, "Value"))
        if name == "LocalFacadePlacements":
            batches.extend(json.loads(prop(item, "Value"))["modules"])
        if parents and prop(parents[-1], "Name") == "FacadeBatches":
            batches.extend(json.loads(prop(item, "Value")))
    return manifest, batches


def target_triangles(path, entries, origin, scale):
    selected = {row["key"]: row for row in entries}
    chunks = defaultdict(dict)
    meshes = defaultdict(list)
    for item, parents in walk_items(path):
        if len(parents) < 2 or prop(parents[-2], "Name") != "Geometry":
            continue
        key = prop(parents[-1], "Name")
        if key in selected:
            chunks[key][prop(item, "Name")] = prop(item, "Value")
    assert set(chunks) == set(selected)
    for key, row in selected.items():
        blob = base64.b64decode("".join(v for _, v in sorted(chunks[key].items())), validate=True)
        positions = geometry_columns(row, blob)[0].astype(float)
        meshes[row["node"]].append((positions + row["center"]) * scale + origin)
    return {node: np.concatenate(parts) for node, parts in meshes.items()}


def mesh(parts):
    vertices = np.concatenate(list(parts)).reshape(-1, 3)
    return trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False)


def place_modules(path, rows, modules, origin, scale, edge, receipt):
    templates = target_triangles(path, rows, np.zeros(3), scale)
    start, along, outward = (np.asarray(edge[k]) for k in ("start", "axis", "outward"))
    placed, retained, suppress = [], [], []
    for module in modules:
        x, y, z = templates["Kit-" + module["kit"]].transpose(2, 0, 1)
        dx, dz = module["along"]
        x = x * module.get("widthScale", 1)
        y = y * module.get("heightScale", 1)
        z = z * module.get("depthScale", 1)
        triangles = np.stack((dx*x-dz*z, y, dz*x+dx*z), axis=-1) + origin + module["xyz"]
        placed.append(triangles)
        xyz = triangles.reshape(-1, 3)
        horizontal = xyz[:, [0, 2]] - start
        stations = horizontal @ along
        offsets = horizontal @ outward
        lo, hi = receipt["station_bounds_m"]
        bottom, top = receipt["elevation_bounds_m"]
        if (module["wall"] == TARGET + "-0-13"
                and module["kit"] in {"BaseCourse", "BeltCourse", "Cornice", "Inset-Fanlight"}
                and stations.min() >= lo and stations.max() <= hi
                and xyz[:, 1].min() >= bottom and xyz[:, 1].max() <= top
                and np.max(abs(offsets)) < .65):
            suppress.append({"placement_id": module["id"], "kit": module["kit"],
                             "station_bounds_m": [float(stations.min()), float(stations.max())],
                             "elevation_bounds_m": [float(xyz[:, 1].min()), float(xyz[:, 1].max())]})
        else:
            retained.append(triangles)
    return placed, retained, suppress


def grade(meshes, edge, points):
    station, depth, elevation, cls, first, last = points.T
    start, along, outward = (np.asarray(edge[key]) for key in ("start", "axis", "outward"))
    clean = (cls == 6) | ((cls == 1) & (first == 1) & (last == 1))
    wall = clean & (station >= 2) & (station <= 38) & (depth > -.35) & (depth < .65)
    wall &= (elevation >= 97.8) & (elevation <= 110.9)
    wall &= (abs(elevation - 102.25) > .40) & (abs(elevation - 103.42) > .40)
    eave = clean & (station >= 2) & (station <= 38) & (depth > .25) & (depth < 2.1)
    eave &= abs(elevation - 111.52) < .35
    xy = start + station[:, None] * along
    eyes = xy[wall] + 3 * outward
    rays = (np.c_[eyes[:, 0], elevation[wall], eyes[:, 1]],
            np.tile([-outward[0], 0, -outward[1]], (len(eyes), 1)), depth[wall], start, outward)
    roof = xy[eave] + depth[eave, None] * outward
    controls = np.c_[roof[:, 0], elevation[eave], roof[:, 1]]
    contact_xy = start + np.linspace(2, 38, 37)[:, None] * along + 3 * outward
    contact_rays = (
        np.c_[contact_xy[:, 0], np.full(37, 101.5), contact_xy[:, 1]],
        np.tile([-outward[0], 0, -outward[1]], (37, 1)), np.zeros(37), start, outward,
    )
    result = {}
    for label, model in meshes.items():
        errs = wall_errors(model, rays)
        d = trimesh.proximity.closest_point(model, controls)[1]
        result[label] = dict(wall_returns=len(errs), wall_hits=int(np.isfinite(errs).sum()),
                             wall_mae_m=float(np.nanmean(errs)), eave_points=len(d),
                             eave_mean_nearest_distance_m=float(d.mean()))
    offsets = wall_errors(meshes["baseline_shell"], contact_rays)
    assert np.isfinite(offsets).all() and max(offsets) < .05
    result["shell_contact"] = {"samples": len(offsets), "max_offset_m": float(max(offsets))}
    return result


def report():
    assignment = next(row for row in read(AREA.parent / "assignments.json") if row["id"] == "19")
    baseline = read(DETAIL / "baseline-audit.json")
    geo = BUILD / "Rebuilt/geometry"
    manifest = read(geo / "manifest.json")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    native, = BUILD.glob("Roblox Studio/**/*.rbxlx")
    overlay, = OVERLAY.glob("*.rbxlx")
    old_meta, modules = metadata(native)
    overlay_meta, _ = metadata(overlay)
    assert old_meta["metersPerStud"] == overlay_meta["metersPerStud"] == scale
    old_rows = [row for row in old_meta["meshes"] if re.match(
        rf"r\d+_c\d+_{TARGET}_\d+_\d+_\d+_(building(?:-wall-finish)?|surveyed_wall_bands)$", row["node"])]
    receipt = read(OVERLAY / "geometry-receipt.json")
    wanted = {r["node"]: r["triangles"] for r in receipt["mesh_nodes"]}
    new_rows = [row for row in overlay_meta["meshes"] if row["node"] in wanted]
    new_counts = Counter()
    for row in new_rows:
        new_counts[row["node"]] += row["faces"]
    assert new_counts == wanted
    assert not any(row["node"] in wanted for row in old_meta["meshes"])
    old = target_triangles(native, old_rows, origin, scale)
    new = target_triangles(overlay, new_rows, origin, scale)
    observed = read(OBS / "edges.json")
    held = OBS / "evaluation_only_lidar.npz"
    held_sha = sha(held)
    assert held_sha == observed["flights"]["evaluation_only_lidar"]["cropped_sha256"]
    edge = observed["features"][EDGE]
    with np.load(held, allow_pickle=False) as archive:
        points = archive[EDGE]
    target_modules = [m for m in modules if m["feature"] == TARGET]
    kits = {"Kit-" + m["kit"] for m in target_modules}
    kit_rows = [row for row in old_meta["meshes"] if row["node"] in kits]
    placed, retained, suppression = place_modules(native, kit_rows, target_modules, origin, scale, edge, receipt)
    scores = grade({
        "baseline_shell": mesh(old.values()),
        "shell_plus_overlay": mesh([*old.values(), *new.values()]),
        "native_with_modules": mesh([*old.values(), *placed]),
        "native_with_modules_plus_overlay": mesh([*old.values(), *placed, *new.values()]),
        "overlay_with_scoped_module_suppression": mesh([*old.values(), *retained, *new.values()]),
    }, edge, points)
    assert scores["shell_plus_overlay"]["wall_hits"] == scores["baseline_shell"]["wall_hits"]
    assert scores["shell_plus_overlay"]["eave_mean_nearest_distance_m"] < scores["baseline_shell"]["eave_mean_nearest_distance_m"]
    scopes = defaultdict(Counter)
    for row in old_meta["meshes"]:
        node = row["node"]
        tile = node[:7]
        if tile in assignment["tiles"]:
            label = re.sub(r"_\d+$", "", node[8:])
            if not re.match(r"[wr]\d", label):
                scopes[tile][label] += row["faces"]
    target_walls = Counter((m["wall"], m["kit"]) for m in target_modules)
    return {
        "feature_id": TARGET, "edge_id": EDGE, "tile": "r04_c07",
        "native_file": str(native), "native_sha256": sha(native),
        "overlay_file": str(overlay), "overlay_sha256": sha(overlay),
        "geometry_source_sha256": receipt["source_sha256"],
        "observation_file": str(held), "observation_sha256": held_sha,
        "transform": {"axes": ["east", "up", "south"], "meters_per_stud": scale,
                      "assembled_origin_m": origin.tolist(), "native_chunk_centers": "add center in studs before scaling",
                      "tile_translation_m": next(t["translation_in_assembled_m"] for t in manifest["tiles"] if t["id"] == "r04_c07")},
        "mesh_nodes": wanted, "baseline_nodes": {node: len(t) for node, t in old.items()},
        "candidate_suppression": suppression, "scores": scores, "tile_nonbuilding_node_faces": scopes,
        "target_modules": [{"wall": w, "kit": k, "count": c} for (w, k), c in sorted(target_walls.items())],
        "baseline_native_sha256_matches": sha(native) == baseline["sha256"],
        "method_limits": "Only target native triangles, needed kit templates and the overlay were decoded. Procedural variants expand the target building placements offline. Older-flight returns were already used in local research."
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
