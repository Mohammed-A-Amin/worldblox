"""Test local survey-driven terrain refinement beneath mapped stairs and bridges."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
import trimesh
from build_transfer import survey_from_pair

from worldblox.campus_environment_grade import _source_ids
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)
from worldblox.survey import PRIMARY, REFERENCE, prepare_survey
from worldblox.terrain import TerrainFaces

MODES = ("released", "symmetric", "lower_only", "contact_limited", "clearance_guard")


def split_edges(vertices, faces, target):
    """Split shared edges once, using the same decision on both sides of a tile edge."""
    directed = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1)
    edges, inverse = np.unique(
        np.sort(directed, axis=2).reshape(-1, 2), axis=0, return_inverse=True
    )
    mids = vertices[edges].mean(axis=1)
    radius = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    active = shapely.dwithin(shapely.points(mids), target, radius)
    mid_index = np.full(len(edges), -1)
    mid_index[active] = len(vertices) + np.arange(active.sum())
    middle = mid_index[inverse].reshape(-1, 3)
    count = (middle >= 0).sum(axis=1)
    output = [faces[count == 0]]
    for n_splits in (1, 2, 3):
        triangles = faces[count == n_splits]
        mid = middle[count == n_splits]
        if not len(triangles):
            continue
        # Rotate without changing orientation. For two split edges, CA is unsplit.
        first = (
            np.argmax(mid >= 0, axis=1)
            if n_splits == 1
            else (np.argmin(mid, axis=1) + 1) % 3
        )
        rotation = (first[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(triangles, rotation, axis=1).T
        ab, bc, ca = np.take_along_axis(mid, rotation, axis=1).T
        if n_splits == 1:
            groups = ((a, ab, c), (ab, b, c))
        elif n_splits == 2:
            groups = ((a, ab, c), (ab, b, bc), (ab, bc, c))
        else:
            groups = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        output.extend(np.column_stack(group) for group in groups)
    return np.vstack((vertices, mids[active])), np.vstack(output)


def prepared(tile, heights, target, survey):
    lo = np.array(tile.bounds[:2])
    hi = np.array(tile.bounds[2:])
    nz, nx = heights.shape
    x, z = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], nz))
    vertices = np.column_stack((x.ravel(), z.ravel()))
    idx = np.arange(nx * nz).reshape(nz, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.vstack(
        [np.stack(tri, axis=-1).reshape(-1, 3) for tri in [(a, c, b), (b, c, d)]]
    )
    released_faces = len(faces)
    if not target.is_empty:
        for _ in range(2):
            vertices, faces = split_edges(vertices, faces, target)
    coarse = TerrainFaces(tile.bounds, heights).height(vertices)
    correction = np.zeros_like(coarse)
    if not target.is_empty:
        inside = shapely.contains_xy(target, *vertices.T)
        points = vertices[inside]
        weight = np.minimum(
            1, shapely.distance(shapely.points(points), target.boundary) / 0.5
        )
        # Empty survey cells use the existing coarse geometry. No change is inferred there.
        measured = np.isfinite(survey.observed_ground(*points.T))
        correction[inside] = np.where(
            measured, weight * (survey.ground(*points.T) - coarse[inside]), 0
        )
    return vertices, faces, coarse, correction, released_faces


def preserve_route_clearance(xy, faces, coarse, change, surfaces, materials, origin):
    """Limit terrain lowering over every overlapping upward route-material triangle."""
    affected = np.flatnonzero(np.any(change[faces] < 0, axis=1))
    if not len(affected):
        return change.copy()
    projected = xy[faces[affected]]
    regions = shapely.polygons(projected)
    tree = shapely.STRtree(regions)
    headroom = np.full(len(affected), np.inf)
    # Each terrain/route pair is planar, so the largest clearance is attained at
    # an intersection vertex. Preserve the original height when already above 30 cm.
    for material in materials:
        mesh = surfaces.get(material)
        if mesh is None:
            continue
        tri = mesh.triangles + origin
        plan = tri[:, :, [0, 2]]
        u, v = plan[:, 1] - plan[:, 0], plan[:, 2] - plan[:, 0]
        upward = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) < -1e-9
        tri, plan = tri[upward], plan[upward]
        polygons = shapely.polygons(plan)
        ri, ti = tree.query(polygons, predicate="intersects")
        if not len(ri):
            continue
        overlap = shapely.intersection(regions[ti], polygons[ri])
        points, pairs = shapely.get_coordinates(overlap, return_index=True)
        route, terrain = ri[pairs], ti[pairs]
        top = interpolate_triangles(plan[route], tri[route, :, 1], points)
        base = interpolate_triangles(
            projected[terrain], coarse[faces[affected[terrain]]], points
        )
        np.minimum.at(headroom, terrain, np.maximum(0, 0.299 - (top - base)))
    guarded = change.copy()
    for corners in faces[affected].T:
        np.maximum.at(guarded, corners, -headroom)
    return guarded


def interpolate_triangles(corners, heights, points):
    u = corners[:, 1] - corners[:, 0]
    v = corners[:, 2] - corners[:, 0]
    delta = points - corners[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) / det
    return (
        heights[:, 0]
        + s * (heights[:, 1] - heights[:, 0])
        + t * (heights[:, 2] - heights[:, 0])
    )


def triangle_mesh(vertices, heights, faces):
    return trimesh.Trimesh(
        np.column_stack([vertices[:, 0], heights, vertices[:, 1]]), faces, process=False
    )


def split(bounds, width):
    if bounds[2] <= 0.45 * width:
        return "west"
    if bounds[0] >= 0.55 * width:
        return "east"
    return "buffer"


def stats_delta(values):
    if not len(values):
        return {"count": 0}
    return {
        "count": len(values),
        "median_abs_m": round(float(np.median(np.abs(values))), 4),
        "p90_abs_m": round(float(np.quantile(np.abs(values), 0.9)), 4),
        "mean_abs_m": round(float(np.mean(np.abs(values))), 4),
    }


def summary(rows, ground):
    result = {}
    for region in ("all", "west", "east", "buffer"):
        data = [row for row in rows if region == "all" or row[0] == region]
        patches = [g for g in ground if region == "all" or g[0] == region]
        by_kind = {}
        for kind in ("road", "steps", "bridge"):
            selected = [row for row in data if row[1] == kind]
            ids = np.array([r[2] for r in selected])
            gaps = np.array([r[3] for r in selected]).reshape(-1, len(MODES))
            modes = {}
            for i, mode in enumerate(MODES):
                buried = gaps[:, i] < -0.02
                old = gaps[:, 0] < -0.02
                elevated = gaps[:, i] > 0.30
                modes[mode] = {
                    "samples": len(gaps),
                    "buried": int(buried.sum()),
                    "buried_ways": len(set(ids[buried])),
                    "resolved": int((old & ~buried).sum()),
                    "new_burials": int((~old & buried).sum()),
                    "new_gaps_over_30cm": int((elevated & (gaps[:, 0] <= 0.30)).sum()),
                    "new_gaps_over_50cm": int(
                        ((gaps[:, i] > 0.50) & (gaps[:, 0] <= 0.50)).sum()
                    ),
                    "worst_burial_m": round(
                        float(max(0, -gaps[:, i].min(initial=0))), 3
                    ),
                }
            by_kind[kind] = modes
        arrays = [g[1] for g in patches]
        residual = np.concatenate(arrays) if arrays else np.zeros((0, len(MODES)))
        changed = np.any(np.abs(residual[:, 1:] - residual[:, :1]) > 0.01, axis=1)
        result[region] = {
            "routes": by_kind,
            "unique_ways": len({r[2] for r in data}),
            "older_ground_proxy_on_changed_cells": {
                mode: stats_delta(residual[changed, i]) for i, mode in enumerate(MODES)
            },
            "older_ground_proxy_all_measured_corridor_cells": {
                mode: stats_delta(residual[:, i]) for i, mode in enumerate(MODES)
            },
        }
    return result


def evaluate(build, cache, patch_dir):
    manifest = json.loads((build / "manifest.json").read_text())
    source = json.loads((build / "sources.json").read_text())
    path = build / manifest["assembly"]
    expected_hash = manifest["assembly_sha256"]
    if (build / "with-south-hall.json").exists():
        place = json.loads((build / "with-south-hall.json").read_text())
        if place["campus_source_sha256"] != expected_hash:
            raise ValueError("Placement refers to a different assembly")
        path = build / "with-south-hall.glb"
        expected_hash = place["output_sha256"]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError("Assembled asset disagrees with its SHA-256 receipt")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    ids = (
        source["survey"]["primary_lidar"]["dataset"],
        source["survey"]["evaluation_only_lidar"]["dataset"],
    )
    survey = (
        prepare_survey(grid, cache / "worldblox", source="alameda")
        if ids == (PRIMARY, REFERENCE)
        else survey_from_pair(grid, cache / "worldblox" / "survey", *ids)
    )
    if _source_ids(source["survey"]) != _source_ids(survey.provenance):
        raise ValueError("Build and evaluation use different surveys")
    scenery = pinned_scenery(grid, cache, source["map"]["responses_sha256"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    ways = [f for f in scenery.features if f.kind in ("steps", "bridge")]
    targets = [f.geometry for f in ways]
    target_index = shapely.STRtree(targets)
    scene = trimesh.load(path, force="scene", process=False)
    rows, ground = [], []
    costs = defaultdict(int)
    seam_edges = defaultdict(list)
    for tile in grid.tiles():
        nearby = target_index.query(tile.polygon.buffer(10), predicate="intersects")
        target = shapely.union_all(target_index.geometries.take(nearby))
        disk_heights = np.load(
            build / "terrain" / (tile.key + ".npy"), allow_pickle=False
        )
        xy, faces, coarse, correction, old_faces = prepared(
            tile, disk_heights, target, survey
        )
        groups = samples_by_material(scenery, tile, grid)
        nearby_materials = defaultdict(list)
        for index in nearby:
            way = ways[index]
            nearby_materials[way.material].append(way.geometry)
        surfaces = surface_meshes(scene, tile.key, set(groups) | set(nearby_materials))
        # Limit excavation to the local measured ground and a small clearance under
        # the actual emitted material. No adjustment where either source is absent.
        min_change = np.zeros_like(coarse)
        for material, shapes in nearby_materials.items():
            active = (correction < 0) & shapely.contains_xy(
                shapely.union_all(shapes), *xy.T
            )
            if not active.any():
                continue
            pts = xy[active]
            top = (
                surface_heights(surfaces.get(material), pts - origin[[0, 2]])
                + origin[1]
            )
            allowed = np.clip(top - coarse[active] - 0.08, correction[active], 0)
            # A border point can occur in only one material batch. Lock original
            # seam heights to avoid depending on the tile chosen for the ray.
            distance = np.min(
                np.minimum(pts - tile.bounds[:2], tile.bounds[2:] - pts), axis=1
            )
            allowed *= np.clip(distance / 0.5, 0, 1)
            min_change[active] = np.minimum(
                min_change[active], np.where(np.isfinite(top), allowed, 0)
            )
        capped = preserve_route_clearance(
            xy,
            faces,
            coarse,
            min_change,
            surfaces,
            set(groups) | set(nearby_materials),
            origin,
        )
        grids = (
            coarse + correction,
            coarse + np.minimum(correction, 0),
            coarse + min_change,
            coarse + capped,
        )
        proposals = [triangle_mesh(xy, h, faces) for h in grids]
        for side, axis, bound, border in (
            ("x", 0, tile.bounds[0], tile.row),
            ("x", 0, tile.bounds[2], tile.row),
            ("z", 1, tile.bounds[1], tile.col),
            ("z", 1, tile.bounds[3], tile.col),
        ):
            on_edge = np.isclose(xy[:, axis], bound, rtol=0, atol=1e-7)
            table = np.column_stack(
                [xy[on_edge, 1 - axis], *(g[on_edge] for g in grids)]
            )
            seam_edges[side, round(bound, 5), border].append(
                table[np.argsort(table[:, 0])]
            )
        costs["released_top_triangles"] += old_faces
        costs["candidate_top_triangles"] += len(faces)
        costs["largest_top_triangles_in_one_tile"] = max(
            costs["largest_top_triangles_in_one_tile"], len(faces)
        )
        if patch_dir:
            patch_dir.mkdir(parents=True, exist_ok=True)
            for mode, proposal in zip(MODES[1:], proposals):
                # Terrain tops are diagnostic patches in the regional metric frame.
                proposal.export(patch_dir / f"{tile.key}-{mode}.glb")

        for material, group in groups.items():
            where = np.array([(x, z) for _, x, z in group])
            local = where - origin[[0, 2]]
            top = surface_heights(surfaces[material], local) + origin[1]
            old = surface_heights(surfaces["ground"], local) + origin[1]
            bases = np.column_stack(
                [old, *(surface_heights(m, where) for m in proposals)]
            )
            if not np.isfinite(bases).all() or not np.isfinite(top).all():
                raise ValueError("Candidate lost mapped-route coverage")
            original = TerrainFaces(tile.bounds, disk_heights).height(where)
            if np.max(np.abs(original - old)) > 0.001:
                raise ValueError("Terrain cache differs from the final asset")
            gaps = top[:, None] - bases
            rows.extend(
                (split(f.centerline.bounds, grid.width), f.kind, f.id, g)
                for (f, _, _), g in zip(group, gaps)
            )

        if target.is_empty:
            continue
        x, z = np.meshgrid(
            np.arange(np.ceil(tile.bounds[0] - 0.5) + 0.5, tile.bounds[2], 1.0),
            np.arange(np.ceil(tile.bounds[1] - 0.5) + 0.5, tile.bounds[3], 1.0),
        )
        inside = shapely.contains_xy(target, x.ravel(), z.ravel())
        centers = np.column_stack([x.ravel()[inside], z.ravel()[inside]])
        older = survey.reference_ground(*centers.T)
        valid = np.isfinite(older)
        centers, older = centers[valid], older[valid]
        if len(centers):
            local = centers - origin[[0, 2]]
            base = surface_heights(surfaces["ground"], local) + origin[1]
            heights = np.column_stack(
                [base, *(surface_heights(m, centers) for m in proposals)]
            )
            if not np.isfinite(heights).all():
                raise ValueError("Candidate lost terrain coverage")
            for region, mask in (
                ("west", centers[:, 0] <= grid.width * 0.45),
                ("east", centers[:, 0] >= grid.width * 0.55),
                (
                    "buffer",
                    (centers[:, 0] > grid.width * 0.45)
                    & (centers[:, 0] < grid.width * 0.55),
                ),
            ):
                ground.append((region, (heights - older[:, None])[mask]))
    seams = [pair for pair in seam_edges.values() if len(pair) == 2]
    if not all(
        a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-4) for a, b in seams
    ):
        raise ValueError("New terrain has mismatched edges")
    return {
        "assembly_sha256": digest,
        "input_source_ids": _source_ids(source["survey"]),
        "osm_responses_sha256": source["map"]["responses_sha256"],
        "actual_terrain_seams_verified": len(seams),
        "cost": dict(costs),
        "by_region": summary(rows, ground),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", type=Path, default=Path("build/berkeley-groundcover-canopy")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--patch-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, evaluate(args.build, args.cache, args.patch_dir))
