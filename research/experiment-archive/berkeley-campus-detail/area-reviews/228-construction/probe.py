"""Probe every native surface at the pinned east access stations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
from audit_native_routes import read_levels, sample_routes
from benchmark_native import geometry_columns, load_place, once, read
from worldblox.grid import Grid
from worldblox.mapdata import load_map

folder = Path("build/berkeley-campus-detail/ground-photo-campus-v21-verified")
manifest = read(folder / "Rebuilt/geometry/manifest.json")
source = read(folder / "Rebuilt/geometry/sources.json")["map"]
grid = Grid(manifest["bounds_wsen"])
_, scenery, pinned = load_map(grid, Path(".cache/osm"), building_passages=True)
assert pinned["responses_sha256"] == source["responses_sha256"]
place = once(folder)
with place.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
assert digest == "4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b"
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
payload, _, blobs, _, _ = load_place(place)
scale = payload["metersPerStud"]
ways = {"w1033736260", "w1033736261"}
routes, xy = sample_routes(scenery)
result = {}
offset = 0
for route, count in routes:
    if route.id in ways:
        xz = xy[offset:offset + count]
        result[route.id] = {
            "tags": route.tags,
            "centerline_m": shapely.get_coordinates(route.centerline).tolist(),
            "stations": [{"xz_m": p.tolist(), "hits": []} for p in xz],
        }
    offset += count

stations = [station for way in result.values() for station in way["stations"]]
xy = np.array([station["xz_m"] for station in stations])
official = read_levels(grid, xy, folder)
for idx, station in enumerate(stations):
    station["standard_audit_m"] = {
        category: round(float(levels[idx]), 4) if np.isfinite(levels[idx]) else None
        for category, levels in official.items()
    }
for mesh in payload["meshes"]:
    blob = blobs[mesh["key"]]
    vertices = np.frombuffer(blob, "<f4", count=mesh["counts"][0] * 3).reshape(-1, 3)
    shift = np.asarray(mesh["center"]) * scale + origin
    vertices = vertices[:, [0, 2]] * scale + shift[[0, 2]]
    ids = np.flatnonzero(((xy >= vertices.min(axis=0)) & (xy <= vertices.max(axis=0))).all(axis=1))
    if not len(ids):
        continue
    faces = geometry_columns(mesh, blob)[0] * scale + shift
    vertices = faces[:, :, [0, 2]]
    for idx in ids:
        point = xy[idx]
        inside_bounds = ((point >= vertices.min(axis=1)) & (point <= vertices.max(axis=1))).all(axis=1)
        tri = faces[inside_bounds]
        a, b, c = tri[:, :, [0, 2]].transpose(1, 0, 2)
        determinant = np.linalg.det(np.stack([b-a, c-a], axis=-1))
        keep = abs(determinant) > 1e-10
        mat = np.stack([b[keep]-a[keep], c[keep]-a[keep]], axis=-1)
        weights = np.linalg.solve(mat, (point-a[keep])[:, :, None])[:, :, 0]
        hit = (weights >= -1e-7).all(axis=1) & (weights.sum(axis=1) <= 1 + 1e-7)
        heights = tri[keep][hit, :, 1]
        y = heights[:, 0] + (weights[hit] * (heights[:, 1:] - heights[:, :1])).sum(axis=1)
        if len(y):
            stations[idx]["hits"].append({
                "node": mesh["node"], "walkable": mesh.get("walkable"),
                "collision_proxy": mesh.get("collisionProxy", False),
                "heights_m": sorted({round(float(level), 4) for level in y}),
                "upward_heights_m": sorted({
                    round(float(level), 4) for level in y[determinant[keep][hit] < 0]
                }),
            })
Path(__file__).with_name("native-probe.json").write_text(json.dumps(result, indent=2) + "\n")
