"""Compare exported crossing paint with adjacent pavement in the independent aerial image."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def evaluate(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    source = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    image = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
    _, scenery, _ = load_map(grid, Path(".cache/osm"))
    scene = trimesh.load(folder / "campus.glb", force="scene", process=False)
    polygons = []
    for node in scene.graph.nodes_geometry:
        if "_paint_" not in node:
            continue
        transform, key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        tri = mesh.triangles[mesh.face_normals[:, 1] > 0.1] + origin
        polygons.extend(shapely.polygons(tri[:, :, [0, 2]]))
    paint = shapely.union_all(polygons)
    cases = []
    camera_choices = []
    for f in scenery.features:
        if f.kind != "road" or not any(
            f.tags.get(k) == "crossing" for k in ("footway", "cycleway", "path")
        ):
            continue
        pattern = f.tags.get("crossing:markings")
        if pattern not in {"lines", "ladder", "zebra", "zebra:double"}:
            continue
        stripe = paint.intersection(f.geometry)
        if stripe.area < 0.1:
            continue
        # Restrict the comparison to the occupied extent of this crossing.
        corridor = stripe.convex_hull.intersection(f.geometry)
        w, n, e, s = corridor.bounds
        x, z = np.meshgrid(np.arange(w + 0.05, e, 0.1), np.arange(n + 0.05, s, 0.1))
        inside = shapely.contains_xy(corridor, x, z)
        x, z = x[inside], z[inside]
        marked = shapely.contains_xy(stripe, x, z)
        if not marked.any() or marked.all():
            continue
        brightness = image.color(x, z).astype(float).mean(axis=1)
        contrast = float(np.mean(brightness[marked]) - np.mean(brightness[~marked]))
        cases.append(
            {
                "id": f.id,
                "pattern": pattern,
                "area_m2": round(stripe.area, 2),
                "brightness_difference": round(contrast, 3),
            }
        )
        if pattern == "zebra" and grid.polygon.covers(f.geometry):
            camera_choices.append((stripe.area, f.id, f))
    _, _, f = max(camera_choices, key=lambda t: (t[0], t[1]))
    a = np.array(f.centerline.coords[0])
    b = np.array(f.centerline.coords[-1])
    forward = (b - a) / np.linalg.norm(b - a)
    eye = a - 2 * forward
    mid = np.array(f.centerline.interpolate(0.5, normalized=True).coords[0])

    def xyz(p, h):
        return (np.array([p[0], float(source.ground(*p)) + h, p[1]]) - origin).tolist()

    (folder / "cameras.json").write_text(
        json.dumps([{"name": f.id, "eye": xyz(eye, 1.85), "target": xyz(mid, 0.25)}])
    )
    return {
        "patterns": dict(Counter(r["pattern"] for r in cases)),
        "brighter_inside": sum(r["brightness_difference"] > 0 for r in cases),
        "median_brightness_difference": float(
            np.median([r["brightness_difference"] for r in cases])
        ),
        "rendered_crossing": f.id,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
