"""Grade two Chávez approach surfaces against an offline native P516 excerpt."""
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


OUT = Path(__file__).resolve().parent
NATIVE = Path("build/berkeley-native-p516")
REPLAY = Path("build/campus-chavez-daylight")
TILES = {"r04_c03", "r04_c04"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stream_positions(place, entries, scale):
    """Walk the XML and decode only the selected native mesh blobs."""
    stack = []
    grouped = defaultdict(list)
    for event, element in ET.iterparse(place, events=("start", "end")):
        if event == "start":
            stack.append(element)
            continue
        if element.tag == "Item" and len(stack) > 1:
            parent = stack[-2]
            name = element.findtext('Properties/string[@name="Name"]')
            if name in entries and element.get("class") == "Folder":
                chunks = sorted(
                    (item.findtext('Properties/string[@name="Name"]'),
                     item.findtext('Properties/string[@name="Value"]'))
                    for item in element.findall("Item")
                )
                data = base64.b64decode("".join(value for _, value in chunks), validate=True)
                entry = entries.pop(name)
                counts = entry["counts"]
                pos = np.frombuffer(data, "<f4", count=counts[0] * 3).reshape(-1, 3)
                offset = 4 * sum(width * count for width, count in zip((3, 3, 2), counts))
                if len(counts) == 4:
                    offset += 4 * counts[3]
                faces = np.frombuffer(data, "<u2", offset=offset).reshape(-1, 3, len(counts))
                assert len(faces) == entry["faces"]
                grouped[entry["node"]].append((pos[faces[:, :, 0]] + entry["center"]) * scale)
            parent_name = parent.findtext('Properties/string[@name="Name"]')
            if parent_name not in entries:
                parent.remove(element)
        stack.pop()
    assert not entries, list(entries)
    return {node: np.concatenate(parts) for node, parts in grouped.items()}


def height(triangles, points):
    result = np.full(len(points), -np.inf)
    low = triangles.min(axis=1)
    high = triangles.max(axis=1)
    for i, (x, z) in enumerate(points):
        ids = (low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 2] <= z) & (high[:, 2] >= z)
        a, b, c = triangles[ids].transpose(1, 0, 2)
        u, v = b-a, c-a
        det = u[:, 0]*v[:, 2] - u[:, 2]*v[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((x-a[:, 0])*v[:, 2] - (z-a[:, 2])*v[:, 0])/det
            t = (u[:, 0]*(z-a[:, 2]) - u[:, 2]*(x-a[:, 0]))/det
        with np.errstate(invalid="ignore"):
            inside = (s >= -1e-7) & (t >= -1e-7) & (s+t <= 1+1e-7)
        if inside.any():
            result[i] = np.max(a[inside, 1] + s[inside]*u[inside, 1] + t[inside]*v[inside, 1])
    return result


def source_triangles(path):
    scene = trimesh.load_scene(path, process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        parts.append(mesh.triangles)
    return np.concatenate(parts)


def main():
    meta_path = next(NATIVE.glob("Roblox Studio/*/conversion.json"))
    place = next(meta_path.parent.glob("*.rbxlx"))
    metadata = read(meta_path)
    native_manifest = read(NATIVE/"Rebuilt/geometry/manifest.json")
    source = read(REPLAY/"manifest.json")
    origin = native_manifest["assembled_origin_east_up_south_m"]
    assert origin == source["assembled_origin_east_up_south_m"]
    assert native_manifest["bounds_wsen"] == source["bounds_wsen"]

    records = defaultdict(list)
    for tile in source["tiles"]:
        if tile["id"] in TILES:
            for record in tile.get("survey_approach_surfaces", []):
                path = Path(record["source"])
                assert sha(path) == record["sha256"] and record["source_origin_m"] == origin
                target = OUT/path.name
                shutil.copyfile(path, target)
                assert sha(target) == record["sha256"]
                local = {**record, "artifact": target.name, "tile": tile["id"],
                         "offset_into_p516_assembled_m": [0, 0, 0]}
                approach = int(path.stem.split("-")[1])
                records[approach].append((local, source_triangles(target)))
    assert sum(map(len, records.values())) == 5

    scope = {entry["key"]: entry for entry in metadata["meshes"]
             if entry["node"][:7] in TILES
             and entry["node"].split("_")[2] in {"asphalt", "ground", "concrete", "pavers", "gravel", "grass"}
             and not entry.get("collisionProxy")}
    decoded = stream_positions(place, scope, metadata["metersPerStud"])
    baseline = np.concatenate(list(decoded.values()))
    measurements = []
    for approach, pieces in sorted(records.items()):
        triangles = np.concatenate([tri for _, tri in pieces])
        lower = triangles.min(axis=(0, 1))
        upper = triangles.max(axis=(0, 1))
        e, s = np.meshgrid(np.arange(lower[0]+.125, upper[0], .25),
                           np.arange(lower[2]+.125, upper[2], .25))
        points = np.column_stack((e.ravel(), s.ravel()))
        deck = height(triangles, points)
        hit = np.isfinite(deck)
        points, deck = points[hit], deck[hit]
        within = (baseline.max(axis=1)[:, 0] >= lower[0]) & (baseline.min(axis=1)[:, 0] <= upper[0])
        within &= (baseline.max(axis=1)[:, 2] >= lower[2]) & (baseline.min(axis=1)[:, 2] <= upper[2])
        native = height(baseline[within], points)
        delta = deck-native
        measurements.append({
            "approach": approach, "samples": len(points), "native_hits": int(np.isfinite(native).sum()),
            "apron_over_native_by_25cm": int((delta > .25).sum()),
            "apron_under_native_by_25cm": int((delta < -.25).sum()),
            "within_25cm": int((np.abs(delta) <= .25).sum()),
            "within_2cm_potential_overlap": int((np.abs(delta) <= .02).sum()),
            "deck_minus_native_median_m": float(np.median(delta[np.isfinite(native)])),
            "mesh_bounds_assembled_m": [lower.tolist(), upper.tolist()],
            "mesh_triangles": len(triangles),
            "native_plus_apron_within_25cm_of_survey_mesh": int((delta >= -.25).sum()),
            "apron_height_difference_percentiles_m": np.percentile(delta[np.isfinite(native)], [0, 10, 50, 90, 100]).tolist(),
            "pieces": [record for record, _ in pieces],
        })
    grade = {
        "host_id": "w24025426", "route_id": "w1363267897",
        "native_place_sha256": sha(place), "conversion_sha256": sha(meta_path),
        "assembled_origin_east_up_south_m": origin, "meters_per_stud": metadata["metersPerStud"],
        "method": "25 cm grid of downward surface probes inside reopened apron meshes. Native terrain and paving only; body clearance, shell, underpasses, and collision are excluded. If apron is below existing geometry the overlay alone will not expose it.",
        "native_nodes": sorted(decoded), "measurements": measurements,
    }
    (OUT/"apron-grade.json").write_text(json.dumps(grade, indent=2)+"\n")
    for result in measurements:
        print({key: value for key, value in result.items() if key != "pieces"})


if __name__ == "__main__":
    main()
