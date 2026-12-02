"""Check exported dome profiles and select pedestrian views with roofline visibility."""

import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.buildings import prepare_building
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

base = Path("build/global-path-bends/final")
after = Path("build/global-domes/berkeley")
grid = Grid()
features, scenery, _ = load_map(grid, Path(".cache/osm"))
survey, reference = [
    prepare_survey(grid, Path(".cache/worldblox"), source=s)
    for s in ["global", "alameda"]
]
origin = np.array(
    json.loads((after / "manifest.json").read_text())[
        "assembled_origin_east_up_south_m"
    ]
)
scenes = [
    trimesh.load(p / "campus.glb", force="scene", process=False) for p in (base, after)
]
cameras, report = [], []
for fid, poly, tags in features:
    if tags.get("roof:shape") != "dome":
        continue
    center = np.array(poly.centroid.coords[0])
    adjacent = {i.replace(":", "_") for i, p, _ in features if p.distance(poly) < 100}
    occluders = []
    w, n, e, s = poly.bounds
    x, z = np.meshgrid(np.arange(np.ceil(w), e), np.arange(np.ceil(n), s))
    xy = np.column_stack([x.ravel(), z.ravel()])
    xy = xy[shapely.contains_xy(poly, *xy.T)]
    ref = reference.reference_surface(*xy.T) - reference.reference_ground(*xy.T)
    ground = prepare_building(poly, tags, survey).wall_ground
    heights, errors = [], []
    shape_errors = {}
    for scene in scenes:
        for node in scene.graph.nodes_geometry:
            if not node.endswith("_building"):
                continue
            feature_id = node[8 : -len("_0_0_0_building")]
            if feature_id not in adjacent:
                continue
            matrix, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(matrix)
            if scene is scenes[-1]:
                occluders.append(mesh)
            if feature_id == fid:
                pred = mesh_heights(mesh, xy - origin[[0, 2]]) + origin[1] - ground
                for year, observed in [
                    (2018, reference.reference_surface(*xy.T)),
                    (2021, reference.surface(*xy.T)),
                ]:
                    ok = np.isfinite(observed + pred)
                    residual = pred[ok] - observed[ok]
                    entry = shape_errors.setdefault(
                        year,
                        {"sites": int(ok.sum()), "median_absolute_shape_error_m": []},
                    )
                    entry["median_absolute_shape_error_m"].append(
                        float(np.median(abs(residual - np.median(residual))))
                        if len(residual)
                        else None
                    )
                heights.append(float(mesh.bounds[1, 1] + origin[1]))
                valid = np.isfinite(ref + pred) & (ref > 2)
                errors.append(
                    float(np.median(abs(ref[valid] - pred[valid])))
                    if valid.any()
                    else None
                )
    target = np.array([center[0], heights[-1] + 0.08, center[1]]) - origin
    candidates = []
    for f in scenery.features:
        if (
            f.kind != "road"
            or f.tags.get("highway") not in {"pedestrian", "footway", "path"}
            or f.centerline.distance(poly) > 95
        ):
            continue
        for d in np.arange(0, f.centerline.length, 4):
            p = f.centerline.interpolate(d)
            if 20 < p.distance(poly) < 95 and grid.polygon.contains(p):
                candidates.append([p.x, float(survey.ground(p.x, p.y)) + 1.75, p.y])
    eyes = np.asarray(candidates) - origin
    direction = target - eyes
    distance = np.linalg.norm(direction, axis=1)
    direction /= distance[:, None]
    # Start the ray at the apex, allowing the entire sightline to be tested in one batch.
    rays = trimesh.util.concatenate(occluders).ray
    hits, idx, _ = rays.intersects_location(
        np.tile(target, (len(eyes), 1)), -direction, multiple_hits=False
    )
    valid_view = np.ones(len(eyes), dtype=bool)
    valid_view[idx] = np.linalg.norm(hits - target, axis=1) > distance[idx]
    indices = np.flatnonzero(valid_view)
    if len(indices):
        j = indices[np.argmin(abs(distance[indices] - 45))]
        cameras.append(
            {"name": tags["name"], "eye": eyes[j].tolist(), "target": target.tolist()}
        )
    report.append(
        {
            "id": fid,
            "name": tags["name"],
            "apex_change_m": heights[1] - heights[0],
            "reference_sites": int(valid.sum()),
            "shape_by_flight": shape_errors,
            "median_error_m": errors,
            "clear_building_sightlines": len(indices),
        }
    )
(after / "cameras.json").write_text(json.dumps(cameras))
Path(__file__).with_name("domes-grade.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(report)
