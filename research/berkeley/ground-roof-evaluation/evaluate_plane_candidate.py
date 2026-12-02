"""Repeat the rejected plane-snap candidate on development buildings only."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from worldblox import experiment
from worldblox.buildings import prepare_building, roof_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey

root = Path.cwd()
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--cache", type=Path, default=Path(".cache"))
cli.add_argument("--output", type=Path, required=True)
args = cli.parse_args()
grid = Grid()
survey = prepare_survey(grid, args.cache / "worldblox")
features, _, maps = load_map(grid, args.cache / "osm")
split = json.loads((root / "research/berkeley/split.json").read_text())
if (
    maps["responses_sha256"] != split["source_snapshot"]["map"]
    or survey.provenance["primary_lidar"]["snapshot_manifest_sha256"]
    != split["source_snapshot"]["survey"]
):
    raise ValueError("Frozen sources have changed")
# Recreate only the named development cases; no eastern or older-flight targets enter.
footprints = {fid: (polygon, tags) for fid, polygon, tags in features}
cases = []
for fid in split["development"]:
    polygon, tags = footprints[fid]
    building = prepare_building(polygon, tags, survey)
    mask = experiment._spatial_mask(building.samples.xy)
    cases.append(
        experiment.Case(
            fid,
            building,
            mask,
            building.samples.xy[~mask],
            building.samples.surface[~mask],
            "same-flight withheld 5m patches",
            None,
        )
    )
policy = read_program(
    json.loads((root / "worldblox/data/policies/roof-v1.json").read_text())
)
changes = []


def planar_top(building, policy, mask):
    top, method, count = roof_heights(building, policy, mask)
    permitted = mask & (
        building.samples.ndvi < policy.resolve(building, mask).canopy_threshold
    )
    pts = building.samples.xy[permitted]
    if len(pts) < 18:
        return top, method, count
    heights = building.samples.surface[permitted]
    local = pts - np.mean(pts, axis=0)
    queries = building.xy - np.mean(pts, axis=0)
    vectors = np.column_stack((local, np.ones(len(local))))
    remaining = np.ones(len(pts), dtype=bool)
    group = np.full(len(pts), -1)
    rng = np.random.default_rng(180)
    templates = []
    for _ in range(8):
        remaining_idx = np.flatnonzero(remaining)
        if len(remaining_idx) < 16:
            break
        best = None
        for _ in range(120):
            ids = rng.choice(remaining_idx, size=3, replace=False)
            if abs(np.linalg.det(vectors[ids])) < 1:
                continue
            plane = np.linalg.solve(vectors[ids], heights[ids])
            if np.hypot(*plane[:2]) > 2:
                continue
            errs = np.abs(vectors[remaining_idx] @ plane - heights[remaining_idx])
            supporters = remaining_idx[errs <= 0.25]
            if best is None or len(supporters) > len(best):
                best = supporters
        if best is None or len(best) < max(16, len(pts) * 0.04):
            break
        plane = np.linalg.lstsq(vectors[best], heights[best], rcond=None)[0]
        supporters = remaining_idx[
            np.abs(vectors[remaining_idx] @ plane - heights[remaining_idx]) <= 0.25
        ]
        if len(supporters) < 16:
            break
        group[supporters] = len(templates)
        remaining[supporters] = False
        templates.append(plane)
    changed = 0
    if templates:
        d, near = cKDTree(local).query(queries, k=10)
        loc = group[near]
        uv = np.column_stack((queries, np.ones(len(queries))))
        for plane_id, coef in enumerate(templates):
            supports = loc == plane_id
            zhat = uv @ coef
            snap = (
                (supports.sum(axis=1) >= 7)
                & (np.where(supports, d, np.inf).min(axis=1) <= 4)
                & (np.abs(zhat - top) <= 1.25)
            )
            changed += int(snap.sum())
            top[snap] = np.maximum(building.bottom + 0.4, zhat[snap])
    changes.append((changed, len(top), len(templates)))
    return top, method, count


def flat_edges(fn):
    coplanar = total = 0.0
    for c in cases:
        b = c.building
        top = fn(b, policy, c.train_mask)[0]
        vertices = np.column_stack([b.xy[:, 0], top, b.xy[:, 1]])
        mesh = trimesh.Trimesh(vertices, b.faces, process=False)
        angles = mesh.face_adjacency_angles
        edges = mesh.face_adjacency_edges
        dist = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        coplanar += dist[angles < np.deg2rad(1)].sum()
        total += dist.sum()
    return coplanar / total


baseline = experiment.evaluate_policy(cases, policy, detail=False)
candidate_flat = flat_edges(planar_top)
changes.clear()
with patch.object(experiment, "roof_heights", planar_top):
    candidate = experiment.evaluate_policy(cases, policy, detail=False)
report = {
    "development_only": True,
    "baseline": baseline,
    "candidate": candidate,
    "fraction_interior_roof_edge_length_under_1_degree": {
        "baseline": float(flat_edges(roof_heights)),
        "candidate": float(candidate_flat),
    },
    "vertices_snapped": sum(c[0] for c in changes),
    "vertices_total": sum(c[1] for c in changes),
    "buildings_with_plane_snap": sum(c[0] > 0 for c in changes),
    "per_building_snap_counts": changes,
}
report["development_ids"] = split["development"]
report["source_snapshot"] = split["source_snapshot"]
args.output.parent.mkdir(parents=True, exist_ok=True)
write_json(args.output, report)
print(json.dumps({"baseline": baseline, "candidate": candidate}))
