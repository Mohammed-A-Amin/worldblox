"""Read Hilgard's south-facing wall triangles and placement anchors from frozen V20."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

import benchmark_native as native
from worldblox.grid import Grid
import worldblox.mapdata as mapdata

HERE = Path(__file__).resolve().parent
HOST = HERE.parents[1] / "ground-photo-campus-v20-verified"
EXPECTED = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
OWNER = "w24025040"


def cached_map(url, cache_dir, sources):
    raw = (cache_dir / (sha256(url.encode()).hexdigest()[:24] + ".json")).read_bytes()
    sources[url] = sha256(raw).hexdigest()
    return json.loads(raw)["elements"]


def extent(values):
    return [float(np.min(values)), float(np.max(values))] if len(values) else None


def main():
    place = native.once(HOST)
    with place.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != EXPECTED:
        raise ValueError(f"Unexpected frozen baseline hash {digest}")
    manifest = native.read(HOST / "Rebuilt/geometry/manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    packed, placements, blobs, _, _ = native.load_place(place)

    mapdata._read = cached_map
    buildings, _, _ = mapdata.load_map(Grid(), Path(".cache/osm"))
    polygon = next(p for key, p, _ in buildings if key == OWNER)
    boundary = np.array(polygon.exterior.coords)
    scale = packed["metersPerStud"]
    wall, = [e for e in packed["meshes"] if OWNER in e["node"] and e["node"].endswith("-wall-finish")]
    xyz = (native.geometry_columns(wall, blobs[wall["key"]])[0] + wall["center"]) * scale + origin
    modules = [m for m in placements["modules"] if m.get("feature") == OWNER]

    runs = []
    for index, (a, b) in enumerate(zip(boundary, boundary[1:])):
        delta = b - a
        length = np.linalg.norm(delta)
        tangent = delta / length
        outward = np.array([tangent[1], -tangent[0]])
        if not polygon.exterior.is_ccw:
            outward *= -1
        offset = (xyz[:, :, [0, 2]] - a) @ outward
        station = (xyz[:, :, [0, 2]] - a) @ tangent
        faces = (np.max(abs(offset), axis=1) < .02) & (np.ptp(xyz[:, :, 1], axis=1) > .1)
        faces &= (np.min(station, axis=1) > -.02) & (np.max(station, axis=1) < length + .02)
        on_run = [m for m in modules if m["wall"] == f"{OWNER}-0-{index}"]
        on_plane = []
        for module in modules:
            anchor = np.array(module["xyz"]) + origin
            direction = np.array(module["along"])
            if abs(direction @ tangent) < .999:
                continue
            displacement = anchor[[0, 2]] - a
            depth = float(displacement @ outward)
            position = float(displacement @ tangent)
            if abs(depth) < .6 and 0 <= position <= length:
                on_plane.append({
                    "id": module["id"], "kit": module["kit"], "station_m": position,
                    "elevation_m": float(anchor[1]), "signed_wall_offset_m": depth,
                })
        runs.append({
            "osm_edge_index": index, "ends_east_south_m": [a.tolist(), b.tolist()],
            "outward_east_south": outward.tolist(), "length_m": float(length),
            "coplanar_wall_triangles": int(faces.sum()),
            "triangle_wall_offset_m": extent(offset[faces]),
            "triangle_station_m": extent(station[faces]),
            "triangle_elevation_m": extent(xyz[faces, :, 1]),
            "geometrically_matched_anchor_counts": dict(Counter(m["kit"] for m in on_plane)),
            "geometrically_matched_anchors": on_plane if outward[1] > .5 else [],
            "placement_counts": dict(Counter(m["kit"] for m in on_run)),
            "placements": on_run if outward[1] > .5 else [],
        })
    result = {
        "baseline": str(place), "sha256": digest, "meters_per_stud": scale,
        "origin_east_up_south_m": origin.tolist(), "packed_bounds_studs": packed["bounds"],
        "wall_node": wall["node"], "wall_total_faces": wall["faces"],
        "owner_native_nodes": [e["node"] for e in packed["meshes"] if OWNER in e["node"]],
        "owner_module_count": len(modules), "runs": runs,
    }
    (HERE / "south-readback.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
