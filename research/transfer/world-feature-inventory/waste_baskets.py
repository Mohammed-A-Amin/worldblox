"""Read back four rim points and the inset floor of mapped baskets in two assembled cities."""
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _measure, load_map


def read_heights(folder, xy, layers):
    manifest = json.loads((folder / "manifest.json").read_text())
    origin = manifest["assembled_origin_east_up_south_m"]
    scene = trimesh.load(folder / "campus.glb", process=False)
    result = np.full(len(xy), np.nan)
    for node in scene.graph.nodes_geometry:
        if not any("_" + layer + "_" in node or node.endswith("_" + layer) for layer in layers):
            continue
        transform, key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(origin)
        lo, hi = mesh.bounds[:, [0, 2]]
        inside = ((xy >= lo) & (xy <= hi)).all(axis=1)
        if inside.any():
            result[inside] = np.fmax(result[inside], mesh_heights(mesh, xy[inside]))
    return result


def grade(city, *, candidate=None, baseline=None):
    candidate = candidate or Path("build") / (city + "-waste-baskets-seated")
    baseline = baseline or Path("build") / (city + "-waste-baskets-control")
    manifest = json.loads((candidate / "manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    _, scenery, _ = load_map(grid, Path(".cache/osm"))
    features = [f for f in scenery.features if f.kind == "waste_basket" and grid.polygon.covers(f.geometry)]
    xy = []
    for f in features:
        w = _measure(f.tags.get("width"), 0.5)
        d = _measure(f.tags.get("depth"), w)
        t = min(0.035, min(w, d) / 8)
        xy.extend(np.asarray(f.geometry.coords) + np.array([
            [0, 0], [(w-t)/2, 0], [-(w-t)/2, 0], [0, (d-t)/2], [0, -(d-t)/2],
        ]))
    xy = np.array(xy)
    for f in features:
        assert f.tags.get("material", "metal") == "metal"
    expected_heights = np.array([_measure(f.tags.get("height"), 0.85) for f in features])
    out = {"ids": [f.id for f in features], "in_bounds_eligible": len(features)}
    for label, folder in (("before", baseline), ("after", candidate)):
        heights = read_heights(folder, xy, {"metal"}).reshape(-1, 5)
        good_rims = np.abs(heights[:, 1:] - heights[:, :1] + 0.035 - expected_heights[:, None]) < 0.02
        out[label] = {"all_four_rims_within_2cm_of_expected_relief": int(good_rims.all(axis=1).sum())}
    support = read_heights(candidate, xy[::5], {"ground", "grass", "pavers", "concrete", "asphalt", "gravel", "brick"})
    gap = heights[:, 0] - 0.035 - support
    out["floor_within_5cm_of_generated_support"] = int((np.abs(gap) <= 0.05).sum())
    out["support_residuals_m"] = [round(float(v), 4) if np.isfinite(v) else None for v in gap]
    return out


if __name__ == "__main__":
    report = {city: grade(city) for city in ("berkeley", "cambridge")}
    Path(__file__).with_name("waste-baskets-grade.json").write_text(json.dumps(report, indent=2) + "\n")
    for city, values in report.items():
        print(city, {k: v for k, v in values.items() if k != "ids"})
