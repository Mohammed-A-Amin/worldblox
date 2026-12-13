"""Read back the frozen bridge corridor and assess survey support."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring
import trimesh

from benchmark_native import geometry_columns, load_place, once
from screen import FLIGHTS, MAP
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "ground-photo-campus-v20-verified"
WAY = 109187411


def main():
    manifest = json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    elements = json.loads(MAP.read_bytes())["elements"]
    nodes = {item["id"]: grid.project(item["lon"], item["lat"])
             for item in elements if item["type"] == "node"}
    ways = {item["id"]: item for item in elements if item["type"] == "way"}
    east, bridge, west = [LineString([nodes[n] for n in ways[i]["nodes"]])
                          for i in (235820789, WAY, 109187408)]
    route = LineString([*substring(east, east.length - 4, east.length).coords,
                        *bridge.coords[1:], *substring(west, 0, 4).coords[1:]])
    station = np.linspace(0.03, route.length - 0.03, 1 + int(route.length / .15))
    points = shapely.get_coordinates(shapely.line_interpolate_point(route, station))
    tangents = np.gradient(points, axis=0)
    across = tangents[:, ::-1] * [-1, 1] / np.linalg.norm(tangents, axis=1)[:, None]
    offsets = (-.55, 0., .55)
    sites = np.concatenate([points + lane * across for lane in offsets])
    center = np.asarray(bridge.centroid.coords[0])
    lo, hi = sites.min(axis=0) - 4, sites.max(axis=0) + 4
    tiles = {tile.key for tile in grid.tiles() if tile.polygon.intersects(Point(center).buffer(20))}
    payload, _, blobs, _, _ = load_place(once(BASE))
    triangles, owners, metadata = [], [], []
    for row in payload["meshes"]:
        if row["node"].removeprefix("Collision-")[:7] not in tiles:
            continue
        tri = (geometry_columns(row, blobs[row["key"]])[0].astype(float) + row["center"]) * payload["metersPerStud"] + origin
        xz = tri[:, :, [0, 2]]
        selected = ((xz.min(axis=1) <= hi) & (xz.max(axis=1) >= lo)).all(axis=1)
        if selected.any():
            cropped = tri[selected]
            owners.extend([len(metadata)] * len(cropped))
            triangles.extend(cropped)
            metadata.append({**{key: row.get(key) for key in
                               ("node", "key", "walkable", "collisionProxy", "faces", "maps")},
                             "crop_faces": len(cropped),
                             "crop_bounds_m": [cropped.min(axis=(0, 1)).tolist(), cropped.max(axis=(0, 1)).tolist()]})
    cloud = np.asarray(triangles).reshape(-1, 3)
    mesh = trimesh.Trimesh(cloud, np.arange(len(cloud)).reshape(-1, 3), process=False)
    rays = np.c_[sites[:, 0], np.full(len(sites), 110.), sites[:, 1]]
    hits, ids, faces = mesh.ray.intersects_location(rays, np.tile([0, -1, 0], (len(rays), 1)))
    by_ray = defaultdict(list)
    for xyz, index, face in zip(hits, ids, faces):
        by_ray[int(index)].append([float(xyz[1]), owners[face]])
    rows = []
    for index, site in enumerate(sites):
        visible = []
        collision = []
        for height, owner in sorted(by_ray[index], reverse=True):
            item = metadata[owner]
            if not item["collisionProxy"]:
                visible.append([height, owner])
            if item["collisionProxy"] or item["walkable"]:
                collision.append([height, owner])
        rows.append(dict(lane=offsets[index // len(station)], station_m=float(station[index % len(station)] - 4),
                         xy=site.tolist(), visible=visible, collision=collision))
    summary = {}
    for mode in ("visible", "collision"):
        summary[mode] = {}
        for lane in offsets:
            lane_rows = [r[mode] for r in rows if r["lane"] == lane]
            floor = [next((h for h, _ in r if 68 < h < 80), np.nan) for r in lane_rows]
            summary[mode][lane] = {"probes": len(floor), "hits_68_to_80": int(np.isfinite(floor).sum()),
                                   "range_m": [float(np.nanmin(floor)), float(np.nanmax(floor))],
                                   "max_step_m": float(np.nanmax(abs(np.diff(floor)))),
                                   "top_owners_68_to_80": Counter(metadata[i]["node"] for r in lane_rows
                                                                  for _, i in [next(((h,i) for h,i in r if 68<h<80), (0,None))]
                                                                  if i is not None)}
    report = dict(origin_m=origin.tolist(), bounds=manifest["bounds_wsen"], bridge_length_m=bridge.length,
                  route_ids=[235820789, WAY, 109187408], metadata=metadata, rows=rows, summary=summary)
    (HERE / "native-readback.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print([(m["node"], m["walkable"], m["collisionProxy"], m["crop_bounds_m"]) for m in metadata])


if __name__ == "__main__":
    main()
