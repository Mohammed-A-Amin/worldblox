"""Replay the Area 13 native readback from the repository root."""
import base64
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path
import re

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from worldblox.grid import Grid
from worldblox.mapdata import parse_map_objects

DETAIL = Path("build/berkeley-campus-detail")
OUT = DETAIL / "area-reviews/13"
NATIVE = Path("build/berkeley-native-p516")
GEOMETRY = Path("Rebuilt/geometry")
MAP = [Path(".cache/osm") / f"{name}.json" for name in
       ("a34cccfeb0fa9cfd8466a8b1", "465d23e7cd2b246f5582fc4b")]
BRIDGE = "w109969437"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def triangles(payload, entry, scale, origin):
    marker = f'<string name="Name">{entry["key"]}</string>'.encode()
    start = payload.find(marker)
    assert start >= 0, entry["key"]
    end = payload.find(b"</Item></Item><Item", start)
    values = re.findall(rb'<string name="Value">([^<]+)</string>', payload[start:end])
    data = base64.b64decode(b"".join(values), validate=True)
    counts = entry["counts"]
    positions = np.frombuffer(data, "<f4", counts[0] * 3).reshape(-1, 3)
    sizes = (12, 12, 8, 4)
    offset = sum(count * size for count, size in zip(counts, sizes))
    indices = np.frombuffer(data, "<u2", offset=offset).reshape(entry["faces"], 3, len(counts))
    return (positions[indices[:, :, 0]].astype(float) + entry["center"]) * scale + origin


def heights(mesh, points):
    """Collect all intersections of a vertical ray with nonvertical triangles."""
    selected = np.array(mesh)
    xz = selected[:, :, [0, 2]]
    a = xz[:, 1] - xz[:, 0]
    b = xz[:, 2] - xz[:, 0]
    den = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    mask = abs(den) > 1e-8
    a, b, den, xz, selected = a[mask], b[mask], den[mask], xz[mask], selected[mask]
    output = []
    for point in points:
        d = point - xz[:, 0]
        u = (d[:, 0] * b[:, 1] - d[:, 1] * b[:, 0]) / den
        v = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / den
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        y = selected[:, :, 1]
        output.append((y[hit, 0] + u[hit] * (y[hit, 1] - y[hit, 0])
                       + v[hit] * (y[hit, 2] - y[hit, 0])).tolist())
    return output


def main():
    assignment = next(row for row in read(OUT.parent / "assignments.json") if row["id"] == "13")
    manifest_path = NATIVE / GEOMETRY / "manifest.json"
    manifest = read(manifest_path)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    grid = Grid(manifest["bounds_wsen"])
    place = next(NATIVE.glob("Roblox Studio/**/*.rbxlx"))
    conversion_path = place.with_name("conversion.json")
    entries = read(conversion_path)["meshes"]
    keys = assignment["tiles"]
    tiles = {tile.key: tile.polygon for tile in grid.tiles() if tile.key in keys}
    objects = {(obj["type"], obj["id"]): obj for path in MAP for obj in read(path)["elements"]}
    relations = [obj for (kind, _), obj in objects.items() if kind == "relation"]
    buildings, scenery, _ = parse_map_objects(grid, objects, {}, relations, building_passages=True)
    bridge = next(poly for fid, poly, _ in buildings if fid == BRIDGE)
    selected = [entry for entry in entries if any(
        entry["node"].removeprefix("Collision-").startswith(key + "_") for key in keys)]
    route_hits = []
    for feature in scenery.features:
        if feature.centerline is None:
            continue
        inside = feature.centerline.intersection(bridge.buffer(-0.15))
        if inside.length > 0.02:
            route_hits.append(dict(id=feature.id, length_m=inside.length, tags=feature.tags))
    near = bridge.buffer(12)
    nearby = [dict(id=f.id, kind=f.kind, tags=f.tags, distance_m=f.geometry.distance(bridge))
              for f in scenery.features if f.geometry.intersects(near)
              and f.kind not in ("tree", "grove")]
    out = dict(source_hashes={str(p): digest(p) for p in [place, manifest_path, conversion_path, *MAP]},
               transform=dict(axes=["east","up","south"], assembled_origin_absolute_m=origin.tolist(),
                              meters_per_stud=scale),
               bridge_polygon_east_south_m=list(bridge.exterior.coords), tile_ground={},
               bridge_crossing_routes=route_hits, bridge_nearby=nearby, buildings={})
    with place.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as payload:
        bridge_parts = {}
        for fid in assignment["building_ids"]:
            parts = [entry for entry in selected if "_" + fid + "_" in entry["node"]]
            out["buildings"][fid] = []
            for entry in parts:
                tris = triangles(payload, entry, scale, origin)
                vertex = tris.reshape(-1, 3)
                if fid == BRIDGE:
                    bridge_parts[entry["node"]] = tris
                out["buildings"][fid].append(dict(node=entry["node"], key=entry["key"],
                    bounds_m=[vertex.min(axis=0).tolist(), vertex.max(axis=0).tolist()],
                    faces=entry["faces"], walkable=entry["walkable"]))
        if "r03_c02" in tiles:
            ground = [triangles(payload, entry, scale, origin) for entry in selected
                      if entry["node"] == "r03_c02_ground"]
            points = [(x, z) for x in np.arange(bridge.bounds[0], bridge.bounds[2], .2)
                      for z in np.arange(bridge.bounds[1], bridge.bounds[3], .2)
                      if bridge.buffer(-.15).contains(Point(x, z))]
            out["bridge_vertical_probes"] = [
                dict(east_south_m=point, terrain_m=max(h) if h else None, **{
                    name: hit[i] for name, hit in bridge_hits.items()})
                for bridge_hits in [{name: heights(mesh, points) for name, mesh in bridge_parts.items()}]
                for i, (point, h) in enumerate(zip(points, heights(np.concatenate(ground), points)))]
        out["route_centerline_readback"] = {}
        for key, tile in tiles.items():
            cohort = [entry for entry in selected if entry["node"].startswith(key + "_")]
            terrain = np.concatenate([triangles(payload, e, scale, origin) for e in cohort
                                      if e["node"] == key + "_ground"])
            paving = np.concatenate([triangles(payload, e, scale, origin) for e in cohort
                                     if e["node"].removeprefix(key + "_").split("_")[0]
                                     in {"asphalt", "concrete", "pavers", "gravel", "wood"}])
            rows = []
            for feature in scenery.features:
                if feature.centerline is None or not (feature.kind in {"steps", "bridge"}
                        or feature.tags.get("name") in {"Oxford Street", "West Circle", "Campanile Way"}):
                    continue
                clipped = feature.centerline.intersection(tile.buffer(-0.08))
                if clipped.length < .12:
                    continue
                points = [clipped.interpolate(t, normalized=True).coords[0]
                          for t in np.linspace(.04, .96, max(3, int(clipped.length / .5)))]
                ground_heights = heights(terrain, points)
                pavement_heights = heights(paving, points)
                gaps = [max(p) - max(g) for p, g in zip(pavement_heights, ground_heights) if p and g]
                rows.append(dict(id=feature.id, kind=feature.kind, tags=feature.tags,
                                 clipped_centerline_length_m=clipped.length,
                                 sample_count=len(points), paired=len(gaps),
                                 below_ground_by_over_0_02_m=sum(gap < -.02 for gap in gaps),
                                 paving_minus_ground_range_m=[min(gaps), max(gaps)] if gaps else None))
            out["route_centerline_readback"][key] = rows
    for key, tile in tiles.items():
        by = Counter()
        steps = []
        canopies = []
        for f in scenery.features:
            if not f.geometry.intersects(tile):
                continue
            by[f.kind] += 1
            if f.kind in ("grove", "tree"):
                canopies.append(f.geometry.intersection(tile))
            if f.tags.get("highway") == "steps":
                steps.append(dict(id=f.id, tags=f.tags, width_m=round(f.geometry.area / max(
                    f.centerline.length, 0.001), 3) if f.centerline is not None else None))
        row = dict(mapped_feature_counts=by, mapped_tree_and_grove_union_m2=unary_union(canopies).area,
                   mapped_steps=steps, exported_faces_by_node=Counter())
        for entry in selected:
            if entry["node"].startswith(key+"_"):
                row["exported_faces_by_node"][entry["node"]] += entry["faces"]
        for label, root in (("baseline", NATIVE), ("candidate", DETAIL / "complete")):
            post = root / GEOMETRY / "terrain" / f"{key}.npy"
            if post.exists():
                z = np.load(post)
                row[label] = dict(sha256=digest(post), shape=z.shape, range_m=[float(z.min()),float(z.max())])
        out["tile_ground"][key] = row
    (OUT / "readback.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
