"""Read back assigned native tiles without decoding the rest of the place."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh
from benchmark_native import geometry_columns, once
from worldblox import mapdata
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

DETAIL = Path("build/berkeley-campus-detail")
OUT = DETAIL / "area-reviews/11"
TILES = {"r02_c06", "r02_c07", "r02_c08"}
PAVING = re.compile(r"_(pavers|asphalt|wood|gravel|concrete|brick)_\d+$")


def read(path):
    return json.loads(path.read_text())


def package_records(place, needed=None):
    """Yield the manifest or selected blobs in separate bounded XML passes."""
    elements, names, pieces = [], [], {}
    for event, element in ET.iterparse(place, events=("start", "end")):
        if event == "start":
            elements.append(element)
            if element.tag == "Item":
                names.append(None)
            continue
        value = element.text or ""
        if element.tag == "string" and names:
            field = element.get("name")
            if field == "Name":
                names[-1] = value
            elif field == "Value":
                if needed is None and names[-1] == "manifest" and "WorldbloxPreview" in names:
                    yield json.loads(value)
                    return
                if needed is not None and len(names) >= 3 and names[-3] == "Geometry" and names[-2] in needed:
                    pieces[names[-1]] = value
        if element.tag == "Item":
            name = names.pop()
            if needed is not None and names and names[-1] == "Geometry" and name in needed:
                yield name, base64.b64decode("".join(pieces[k] for k in sorted(pieces)), validate=True)
                pieces.clear()
        elements.pop()
        if elements:
            elements[-1].remove(element)


def mesh(triangles):
    if not triangles:
        return None
    vertices, index = np.unique(np.concatenate(triangles).reshape(-1, 3), axis=0, return_inverse=True)
    return trimesh.Trimesh(vertices=vertices, faces=index.reshape(-1, 3), process=False)


def walk_probes(route, spacing):
    return shapely.get_coordinates(shapely.line_interpolate_point(
        route, np.linspace(.05, route.length - .05, 1 + int(route.length / spacing))))


def main(folder, label):
    assignment = next(a for a in read(DETAIL / "area-reviews/assignments.json") if a["id"] == "11")
    ids = assignment["building_ids"]
    source = folder / "Rebuilt/geometry"
    manifest = read(source / "manifest.json")
    map_hashes = read(source / "sources.json")["map"]["responses_sha256"]
    original = mapdata._read

    def cached_only(url, cache, sources):
        path = cache / (sha256(url.encode()).hexdigest()[:24] + ".json")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != map_hashes.get(url):
            raise ValueError(f"No matching pinned map response for {url}")
        return original(url, cache, sources)

    mapdata._read = cached_only
    grid = Grid(manifest["bounds_wsen"])
    footprints, scenery, _ = mapdata.load_map(grid, Path(".cache/osm"), building_passages=True)
    features = {f.id: f for f in scenery.features}
    shapes = {fid: (shape, tags) for fid, shape, tags in footprints}
    source_rows = {f["id"]: f for f in manifest["features"]}
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    place = once(folder)
    with place.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    payload = next(package_records(place))
    scale = payload["metersPerStud"]
    selected = {m["key"]: m for m in payload["meshes"]
                if m["node"].removeprefix("Collision-")[:7] in TILES}
    groups, node_records, index = defaultdict(list), defaultdict(list), defaultdict(Counter)
    count = 0
    packed_doors = defaultdict(set)
    for key, blob in package_records(place, selected):
        entry = selected[key]
        name = entry["node"]
        raw_name = name.removeprefix("Collision-")
        tile = raw_name[:7]
        local = geometry_columns(entry, blob)[0]
        tri = (local.astype(float) + entry["center"]) * scale + origin
        count += 1
        kind = raw_name.split("_")[2]
        index[tile][kind if kind.isalpha() else "structure"] += 1
        if raw_name.endswith("_ground"):
            groups["ground"].append(tri)
        if PAVING.search(raw_name) and entry.get("walkable"):
            groups["paving"].append(tri)
        if kind == "foliage" and not entry.get("collisionProxy"):
            groups["foliage"].append(tri)
        for fid in ids:
            if f"_{fid}_" in raw_name:
                node_records[fid].append(name)
                if raw_name.endswith("_mapped_doors"):
                    packed_doors[fid].add(name)
                if entry.get("walkable") and raw_name.endswith("_building"):
                    groups[fid].append(tri)
    assert count == len(selected), (count, len(selected))

    ground, paving, canopy = (mesh(groups[k]) for k in ("ground", "paving", "foliage"))
    walks = mesh(groups["ground"] + groups["paving"])
    area = shapely.union_all([tile.polygon for tile in grid.tiles() if tile.key in TILES])
    routes, stair_checks = {}, {}
    area_paths = [f for f in features.values() if f.centerline is not None
                  and f.tags.get("highway") in {"footway", "path", "pedestrian", "steps"}
                  and area.intersects(f.centerline)]
    for f in area_paths:
        parts = [p for p in shapely.get_parts(area.intersection(f.centerline)) if p.geom_type == "LineString" and p.length > .15]
        if not parts:
            continue
        xy = np.concatenate([walk_probes(p, 2.0) for p in parts])
        floor = mesh_heights(walks, xy)
        foliage = mesh_heights(canopy, xy)
        paved = mesh_heights(paving, xy)
        routes[f.id] = {"probes": len(xy), "floor_hits": int(np.isfinite(floor).sum()),
                        "paving_hits": int(np.isfinite(paved).sum()),
                        "canopy_hits": int(np.isfinite(foliage).sum())}
        if f.tags.get("highway") == "steps":
            xy = np.concatenate([walk_probes(p, .20) for p in parts])
            tread = mesh_heights(paving, xy)
            terrain = mesh_heights(ground, xy)
            stair_checks[f.id] = {"stations": len(xy), "paving_hits": int(np.isfinite(tread).sum()),
                                  "below_terrain_2cm": int((tread < terrain - .02).sum()),
                                  "max_burial_m": float(np.nanmax(np.r_[0, terrain - tread])),
                                  "tags": f.tags}
    passages = {}
    for fid in ("w1034049275", "w1365856727", "w1365856728"):
        host = "w24025035"
        line = features[fid].centerline.intersection(shapes[host][0].buffer(-.12)).intersection(area)
        parts = [p for p in shapely.get_parts(line) if p.geom_type == "LineString" and p.length > .15]
        xy = np.concatenate([walk_probes(p, .4) for p in parts])
        shell = mesh(groups[host])
        floor = mesh_heights(walks, xy)
        known = np.isfinite(floor)
        xy, floor = xy[known], floor[known]
        hit_mid, hit_head = [shell.contains(np.c_[xy[:, 0], floor + height, xy[:, 1]]) for height in (1.1, 1.65)]
        passages[fid] = {"probes": len(known), "floor_hits": len(floor),
                         "both_blocked": int((hit_mid & hit_head).sum()),
                         "either_blocked": int((hit_mid | hit_head).sum()),
                         "shell_watertight": shell.is_watertight}
    tags_by_id = {fid: shapes[fid][1] for fid in ids}
    report = dict(place=str(place), place_sha256=digest, map_responses_sha256=map_hashes,
                  tile_ids=sorted(TILES), chunks_decoded=count, meters_per_stud=scale,
                  assembled_origin_east_up_south_m=origin.tolist(), tile_chunk_categories=index,
                  ids={fid: dict(name=source_rows[fid]["name"], map_tags=tags_by_id[fid],
                                 nearby_buildings=sorted((round(shapes[fid][0].distance(geo), 2), other)
                                                         for other, (geo, _) in shapes.items() if other != fid)[:4],
                                 packed_mapped_door_nodes=sorted(packed_doors[fid]),
                                 packed_nodes=sorted(set(node_records[fid]))) for fid in ids},
                  pedestrian_routes=routes, stairs=stair_checks, hildebrand=passages)
    (OUT / f"{label}-readback.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{count} chunks from {len(TILES)} tiles, {len(routes)} routes, {len(stair_checks)} stair ways")
    print(passages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("label", choices=("p516", "complete"))
    args = parser.parse_args()
    main(args.folder, args.label)
