"""Inspect mapped outdoor route centerlines against the actual exported tile meshes."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh

from .experiment import mesh_heights
from .export import write_json
from .grid import Grid
from .mapdata import _surface_candidate, parse_map_objects

ROUTES = {"road", "steps", "bridge"}
SPACING_M = 5.0
BURIAL_TOLERANCE_M = 0.02


def verified_file(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Snapshot SHA-256 mismatch for {path}")
    return raw


def pinned_scenery(grid, cache, responses):
    if not responses:
        raise ValueError("Build has no pinned OSM response hashes")
    objects, relations = {}, {}
    # The compiler first merges /map responses, then fills missing relation members.
    for url in sorted(responses, key=lambda u: ("/map.json?" not in u, u)):
        path = cache / "osm" / (sha256(url.encode()).hexdigest()[:24] + ".json")
        elements = json.loads(verified_file(path, responses[url]))["elements"]
        for obj in elements:
            key = obj["type"], obj["id"]
            previous = objects.setdefault(key, obj)
            if "/map.json?" in url and previous != obj:
                raise ValueError(f"Overlapping OSM snapshots disagree on {key}")
            if (
                "/map.json?" in url
                and key[0] == "relation"
                and _surface_candidate(obj.get("tags", {}))
            ):
                relations[key] = obj
    _, scenery, _ = parse_map_objects(grid, objects, responses, relations.values())
    return scenery


def sample_line(line):
    """Midpoint bins preserve even sub-five-meter segments and clipped fragments."""
    if line.is_empty:
        return
    if line.geom_type in ("GeometryCollection", "MultiLineString"):
        for part in line.geoms:
            yield from sample_line(part)
    if line.geom_type == "LineString":
        coords = np.asarray(line.coords)
        for start, delta in zip(coords[:-1], np.diff(coords, axis=0)):
            bins = int(np.ceil(np.linalg.norm(delta) / SPACING_M))
            for i in range(bins):
                yield start + delta * ((i + 0.5) / bins)


def samples_by_material(scenery, tile, grid):
    groups = defaultdict(list)
    region = tile.polygon
    _, _, east, south = tile.bounds
    for i in sorted(scenery.index.query(region, predicate="intersects")):
        way = scenery.features[i]
        if way.kind not in ROUTES:
            continue
        for x, z in sample_line(way.centerline.intersection(region)):
            # Every boundary-aligned centerline belongs to exactly one tile.
            if (x >= east and tile.col + 1 < grid.cols) or (
                z >= south and tile.row + 1 < grid.rows
            ):
                continue
            groups[way.material].append((way, x, z))
    return groups


def surface_meshes(scene, tile_id, materials):
    result = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        prefix = tile_id + "_"
        if not node.startswith(prefix):
            continue
        label = node[len(prefix) :]
        material, _, batch = label.rpartition("_")
        if label == "ground":
            material = "ground"
        elif not batch.isdecimal() or material not in materials:
            continue
        matrix, geom = scene.graph[node]
        mesh = scene.geometry[geom]
        if not np.array_equal(matrix, np.eye(4)):
            mesh = mesh.copy()
            mesh.apply_transform(matrix)
        result[material].append(mesh)
    return {name: trimesh.util.concatenate(parts) for name, parts in result.items()}


def classify(ground, top):
    if not np.isfinite(ground):
        return "terrain_unavailable"
    if not np.isfinite(top):
        return "route_material_missing"
    if top < ground - BURIAL_TOLERANCE_M:
        return "below_terrain"
    return "material_present_at_or_above_terrain"


def surface_heights(mesh, xy):
    if mesh is None:
        return np.full(len(xy), np.nan)
    return mesh_heights(mesh, xy)


def inspect_routes(directory, cache):
    manifest = json.loads((directory / "manifest.json").read_text())
    responses = json.loads((directory / "sources.json").read_text())["map"][
        "responses_sha256"
    ]
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    scenery = pinned_scenery(grid, cache, responses)
    entries = {entry["id"]: entry for entry in manifest["tiles"]}
    if len(entries) != len(manifest["tiles"]) or set(entries) != {
        t.key for t in grid.tiles()
    }:
        raise ValueError(
            "Manifest does not describe every tile in the selected grid exactly once"
        )

    totals, ways, tiles = Counter(), {}, []
    for tile in grid.tiles():
        entry = entries[tile.key]
        if not np.allclose(
            tile.bounds, entry["bounds_east_south_m"], rtol=0, atol=1e-6
        ):
            raise ValueError(f"Manifest bounds do not match the grid for {tile.key}")
        raw = verified_file(directory / entry["glb"], entry["sha256"])
        groups = samples_by_material(scenery, tile, grid)
        scene = trimesh.load(
            BytesIO(raw), file_type="glb", force="scene", process=False
        )
        surfaces = surface_meshes(scene, tile.key, groups)
        counts, tile_ways = Counter(), set()
        for material, points in groups.items():
            xy = np.array([(x, z) for _, x, z in points]) - tile.bounds[:2]

            for (way, x, z), ground, top in zip(
                points,
                surface_heights(surfaces.get("ground"), xy),
                surface_heights(surfaces.get(material), xy),
            ):
                state = classify(ground, top)
                counts[state] += 1
                tile_ways.add(way.id)
                if way.id not in ways:
                    ways[way.id] = {
                        "id": way.id,
                        "name": way.tags.get("name"),
                        "kind": way.kind,
                        "highway": way.tags["highway"],
                        "surface_tag": way.tags.get("surface"),
                        "export_material": material,
                        "tiles": [],
                        "samples": Counter(),
                        "findings": [],
                    }
                record = ways[way.id]
                record["samples"][state] += 1
                if not record["tiles"] or record["tiles"][-1] != tile.key:
                    record["tiles"].append(tile.key)
                if state != "material_present_at_or_above_terrain":
                    finding = {
                        "tile": tile.key,
                        "state": state,
                        "east_m": round(x, 3),
                        "south_m": round(z, 3),
                    }
                    if state == "below_terrain":
                        finding["depth_m"] = round(ground - top, 3)
                    record["findings"].append(finding)
        totals.update(counts)
        tiles.append({"id": tile.key, "ways": len(tile_ways), "samples": dict(counts)})
    return {
        "bounds_wsen": grid.bounds,
        "source_responses_sha256": responses,
        "tile_glbs_sha256": {key: entry["sha256"] for key, entry in entries.items()},
        "scope": "Input consistency for compiler-supported outdoor linear roads, paths, bridges and steps. "
        "Each positive-length centerline segment clipped to a tile is sampled at its bin midpoints. "
        "The highest upward triangle of the expected material is compared with the exported ground. "
        "Merged scenery has no per-way mesh IDs; another object of that material can supply a hit. "
        "These tests do not verify actual street positions, width, appearance, accessibility or occlusion by other objects.",
        "max_sample_spacing_m": SPACING_M,
        "burial_tolerance_m": BURIAL_TOLERANCE_M,
        "totals": {
            "tiles": len(tiles),
            "ways": len(ways),
            "samples": sum(totals.values()),
            "ways_with_findings": sum(bool(w["findings"]) for w in ways.values()),
            "by_status": dict(totals),
        },
        "tiles": tiles,
        "ways": [ways[key] for key in sorted(ways)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    report = inspect_routes(args.directory, args.cache)
    write_json(args.directory / "street-review.json", report)
    print(json.dumps(report["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
