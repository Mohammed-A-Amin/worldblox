"""Fit terrain inside mapped stair corridors to measured bare earth, protecting adjacent routes."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
import trimesh
from generate import read_glb, wire_glb, write_json

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.street_review import samples_by_material, surface_heights, surface_meshes
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "circulation-refinement"))
from assemble import compact_top, replace_ground, textured_solid
from evaluate import prepared, preserve_route_clearance, split_edges, triangle_mesh


def run(base, source, target, guard=False):
    if target.exists():
        raise ValueError("Choose fresh output")
    man = json.loads((base / "manifest.json").read_text())
    grid = Grid(man["bounds_wsen"], man["tile_size_m"])
    origin = np.array(man["assembled_origin_east_up_south_m"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    features, scenery, _ = load_map(grid, Path(".cache/osm"))
    stairs = [f.geometry for f in scenery.features if f.kind == "steps"]
    other = [
        f.geometry
        for f in scenery.features
        if f.kind in ("road", "bridge", "waterway", "water")
    ] + [p for _, p, _ in features]
    stairs, other = shapely.STRtree(stairs), shapely.STRtree(other)
    tree, raw = read_glb(source / "campus.glb")
    blob = bytearray(raw)
    scene = trimesh.load(base / "campus.glb", force="scene", process=False)
    nodes = {n["name"]: n for n in tree["nodes"]}
    totals = defaultdict(list)
    largest = 0
    for tile in grid.tiles():
        bounds = tile.polygon.buffer(14)
        inside = stairs.query(bounds)
        if not len(inside):
            continue
        corridor = shapely.union_all(stairs.geometries.take(inside)).buffer(0.65)
        obstacles = shapely.union_all(other.geometries.take(other.query(bounds)))
        xy, faces, _, _, _ = prepared(
            tile, np.load(base / "terrain" / (tile.key + ".npy")), corridor, survey
        )
        xy, faces = split_edges(xy, faces, corridor)
        field = TerrainFaces(
            tile.bounds, np.load(base / "terrain" / (tile.key + ".npy"))
        )
        coarse = field.height(xy)
        dx = np.minimum(
            xy - np.array(tile.bounds[:2]), np.array(tile.bounds[2:]) - xy
        ).min(axis=1)
        mask = shapely.contains_xy(corridor, *xy.T) & (dx > 0.01)
        # Do not move a triangle under an ordinary route or building.
        active = np.flatnonzero(mask[faces].any(axis=1))
        protected = active[
            shapely.intersects(shapely.polygons(xy[faces[active]]), obstacles)
        ]
        mask[faces[protected].ravel()] = False
        xy_active = xy[mask]
        actual = survey.observed_ground(*xy_active.T)
        taper = np.minimum(
            1, shapely.distance(shapely.points(xy_active), corridor.boundary) / 0.5
        )
        delta = np.zeros(len(xy))
        delta[mask] = np.where(
            np.isfinite(actual),
            np.clip(survey.ground(*xy_active.T) - coarse[mask], -0.95, 0) * taper,
            0,
        )
        groups = samples_by_material(scenery, tile, grid)
        surfaces = surface_meshes(
            scene,
            tile.key,
            set(groups) | {f.material for f in scenery.features if f.kind == "steps"},
        )
        if guard:
            delta = preserve_route_clearance(
                xy, faces, coarse, delta, surfaces, surfaces.keys() - {"ground"}, origin
            )
        high = coarse + delta
        patch = compact_top(triangle_mesh(xy, high, faces), field)
        name = tile.key + "_ground"
        _, key = scene.graph[name]
        updated = textured_solid(patch, tile, origin[1], scene.geometry[key])
        replace_ground(tree, blob, nodes[name], updated)
        largest = max(largest, len(updated.faces))
        for mat, rows in groups.items():
            points = np.array([[x, z] for _, x, z in rows])
            top = (
                surface_heights(surfaces.get(mat), points - origin[[0, 2]]) + origin[1]
            )
            old = field.height(points)
            new = surface_heights(patch, points)
            for k in {r[0].kind for r in rows}:
                keep = np.array([r[0].kind == k for r in rows]) & np.isfinite(
                    top + new + old
                )
                totals[k].extend(np.column_stack((top - old, top - new))[keep].tolist())
    tree["buffers"][0]["byteLength"] = len(blob)
    target.mkdir(parents=True)
    (target / "campus.glb").write_bytes(wire_glb(tree, blob))
    report = {}
    for k, values in totals.items():
        v = np.array(values)
        report[k] = {
            "n": len(v),
            "buried": (v < -0.02).sum(axis=0).tolist(),
            "new_gaps_over_30cm": int(((v[:, 1] > 0.30) & (v[:, 0] <= 0.30)).sum()),
            "max_lowering_m": float(np.max(v[:, 1] - v[:, 0])),
        }
    write_json(
        target / "terrain.json", {"routes": report, "largest_ground_mesh": largest}
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--guard", action="store_true")
    a = p.parse_args()
    run(a.base, a.source, a.target, a.guard)
