"""Grade the end-to-end P508/P509 campus pair at newly trimmed pavement."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import numpy as np
import shapely
import trimesh

from worldblox import mapdata
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid


P508_REVISION = "fd18f0eb0d09d3920eebb34f7e135874d08d8d42"
P509_REVISION = "1bac042d5fc56023ad900d793859ee47fe1b7b93"
MATERIAL = re.compile(r"_(asphalt|concrete|pavers|stone|brick|gravel|wood)_\d+$")
DEPTH_TOLERANCE_M = 0.00001


def rule_at_revision(revision):
    path = "worldblox/mapdata.py"
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)
    name = mapdata._footway_service_surface.__name__
    rule = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = vars(mapdata).copy()
    exec(compile(ast.Module(body=[rule], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


def probe_locations(grid, scenery):
    previous = rule_at_revision(P508_REVISION)
    candidate = rule_at_revision(P509_REVISION)
    groups = defaultdict(list)
    tiles = list(grid.tiles())
    for feature in scenery.features:
        if feature.tags.get("highway") != "footway":
            continue
        original = feature.geometry.intersection(grid.polygon)
        before = previous(feature, scenery, original)
        after = candidate(feature, scenery, original)
        for area in shapely.get_parts(before.difference(after)):
            if area.area <= 1e-6:
                continue
            margin = area.buffer(0.25)
            x_min, z_min, x_max, z_max = margin.bounds
            east, south = np.meshgrid(np.arange(x_min, x_max, 0.08), np.arange(z_min, z_max, 0.08))
            xy = np.column_stack((east.ravel(), south.ravel()))
            xy = np.vstack((area.representative_point().coords, xy[shapely.intersects_xy(margin, *xy.T)]))
            for tile in tiles:
                inside = shapely.intersects_xy(tile.polygon, *xy.T)
                if inside.any():
                    groups[tile.key].append((feature.id, xy[inside]))
    return groups


def pavement_depths(scene, tile_id, world_offset, xy):
    by_material = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        if node.startswith(tile_id + "_") and (match := MATERIAL.search(node)):
            by_material[match[1]].append(node)
    if not by_material:
        return np.full(len(xy), -np.inf), np.zeros(len(xy), dtype=bool), np.zeros(len(xy), dtype=bool)
    layers = np.array([mesh_heights(_world_mesh(scene, nodes, world_offset), xy) for nodes in by_material.values()])
    ordered = np.sort(np.where(np.isfinite(layers), layers, -np.inf), axis=0)
    overlap = np.isfinite(layers).sum(axis=0) >= 2
    close = np.zeros(len(xy), dtype=bool)
    if len(ordered) >= 2:
        close[overlap] = ordered[-1, overlap] - ordered[-2, overlap] <= DEPTH_TOLERANCE_M
    return ordered[-1], overlap, close


def grade(base, candidate, cache):
    packages = (base, candidate)
    manifests = [json.loads((path / "manifest.json").read_text()) for path in packages]
    sources = [json.loads((path / "sources.json").read_text()) for path in packages]
    if sources[0] != sources[1]:
        raise ValueError("Builds used different source data")
    before, after = manifests
    fields = ("bounds_wsen", "tile_size_m", "meters_per_stud", "assembled_origin_east_up_south_m", "policy")
    if any(before[field] != after[field] for field in fields):
        raise ValueError("Builds used different bounds, placement, or roof policy")
    grid = Grid(before["bounds_wsen"], before["tile_size_m"])
    origin = np.asarray(before["assembled_origin_east_up_south_m"])
    with patch("worldblox.mapdata.urlopen", side_effect=RuntimeError("Missing frozen OSM response")):
        _, scenery, map_source = mapdata.load_map(grid, cache / "osm")
    if map_source["responses_sha256"] != sources[0]["map"]["responses_sha256"]:
        raise ValueError("OSM cache differs from the exported snapshot")
    points = probe_locations(grid, scenery)
    if not points:
        raise ValueError("No new pavement trims to grade")

    changed_tiles, rows = [], []
    assemblies = [trimesh.load_scene(p / m["assembly"], process=False) for p, m in zip(packages, manifests, strict=True)]
    for a, b in zip(before["tiles"], after["tiles"], strict=True):
        tile_id = a["id"]
        if tile_id != b["id"] or a["translation_in_assembled_m"] != b["translation_in_assembled_m"]:
            raise ValueError(f"Different placement for tile {tile_id}")
        if a["sha256"] != b["sha256"]:
            changed_tiles.append(tile_id)
        if tile_id not in points:
            continue
        groups = points[tile_id]
        xy = np.concatenate([probes for _, probes in groups])
        offset = origin + a["translation_in_assembled_m"]
        native = []
        for package, tile, assembly in zip(packages, (a, b), assemblies, strict=True):
            local = trimesh.load_scene(package / tile["glb"], process=False)
            sample = pavement_depths(local, tile_id, offset, xy)
            placed = pavement_depths(assembly, tile_id, origin, xy)
            np.testing.assert_allclose(sample[0], placed[0], atol=1e-8, rtol=0)
            for on_tile, on_campus in zip(sample[1:], placed[1:], strict=True):
                np.testing.assert_array_equal(on_tile, on_campus)
            native.append(sample)
        cursor = 0
        for way_id, probes in groups:
            section = slice(cursor, cursor + len(probes))
            top0, multiple0, close0 = (layer[section] for layer in native[0])
            top1, multiple1, close1 = (layer[section] for layer in native[1])
            hit0, hit1 = np.isfinite(top0), np.isfinite(top1)
            paired = hit0 & hit1
            rows.append(dict(
                way=way_id, tile=tile_id, probes=len(probes),
                coverage_lost=int((hit0 & ~hit1).sum()), coverage_gained=int((~hit0 & hit1).sum()),
                multiple_before=int(multiple0.sum()), multiple_after=int(multiple1.sum()),
                close_before=int(close0.sum()), close_after=int(close1.sum()), new_close=int((~close0 & close1).sum()),
                max_top_change_m=float(np.max(np.abs(top0[paired] - top1[paired]), initial=0)),
            ))
            cursor += len(probes)

    sum_fields = ("probes", "coverage_lost", "coverage_gained", "multiple_before", "multiple_after", "close_before", "close_after", "new_close")
    totals = {key: sum(row[key] for row in rows) for key in sum_fields}
    totals["max_top_change_m"] = max(row["max_top_change_m"] for row in rows)
    by_way = defaultdict(lambda: np.zeros(2, dtype=int))
    for row in rows:
        by_way[row["way"]] += [row["close_before"], row["close_after"]]
    return dict(
        control_assembly_sha256=before["assembly_sha256"], candidate_assembly_sha256=after["assembly_sha256"],
        sampled_tiles=len(points), changed_tiles=changed_tiles, footways=len(by_way),
        improved_ways=sum(int(a > b) for a, b in by_way.values()), regressed_ways=sum(int(a < b) for a, b in by_way.values()),
        close_depth_tolerance_m=DEPTH_TOLERANCE_M, totals=totals, rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    result = grade(args.base, args.candidate, args.cache)
    write_json(args.report, result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
