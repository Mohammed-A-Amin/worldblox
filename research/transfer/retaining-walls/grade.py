"""Compare paired cross-wall elevations in the ordinary GLB and two airborne flights."""

import json
from pathlib import Path

import numpy as np
import trimesh
from stations import stations

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import prepare_survey

base = Path("build/global-feature-inventory/berkeley")
manifest = json.loads((base / "manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
origin = np.array(manifest["assembled_origin_east_up_south_m"])
records = stations(base, grid)
points = [
    np.array(r["center"]) + k * np.array(r["left"])
    for r in records
    for k in (1.5, -1.5)
]
points = np.array(points)
scene = trimesh.load(base / "campus.glb", force="scene", process=False)
tiles = []
for n in scene.graph.nodes_geometry:
    if n.endswith("_ground"):
        matrix, key = scene.graph[n]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(matrix)
        tiles.append(mesh)
yh = mesh_heights(trimesh.util.concatenate(tiles), points - origin[[0, 2]]) + origin[1]
ref = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
for key, ys in [
    ("mesh", yh),
    ("2018", ref.reference_ground(*points.T)),
    ("2021", ref.observed_ground(*points.T)),
]:
    delta = ys[::2] - ys[1::2]
    for r, h in zip(records, delta, strict=True):
        r[key] = float(h) if np.isfinite(h) else None
summary = {}
for year in ("2018", "2021"):
    usable = [r for r in records if r[year] is not None and r["mesh"] is not None]
    agg = []
    for way in sorted({r["way"] for r in usable}):
        sample = [r for r in usable if r["way"] == way]
        observed = np.array([r[year] for r in sample])
        pred = np.array([r["mesh"] for r in sample])
        agg.append(
            {
                "way": way,
                "stations": len(sample),
                "observed_delta_m": float(np.median(observed)),
                "mesh_delta_m": float(np.median(pred)),
                "mae_m": [
                    float(np.median(abs(v - observed)))
                    for v in (pred, np.maximum(pred, 0.5), np.maximum(pred, 0.9))
                ],
            }
        )
    summary[year] = {
        "stations": len(usable),
        "ways": len(agg),
        "positive_median": sum(v["observed_delta_m"] > 0 for v in agg),
        "median_per_way_error_m": np.median([v["mae_m"] for v in agg], axis=0).tolist(),
        "per_way": agg,
    }
out = Path(__file__).parent
(out / "grade.json").write_text(
    json.dumps({"stations": records, "summary": summary}, indent=2) + "\n"
)
print(
    len(records),
    {
        year: {k: v for k, v in s.items() if k != "per_way"}
        for year, s in summary.items()
    },
)
