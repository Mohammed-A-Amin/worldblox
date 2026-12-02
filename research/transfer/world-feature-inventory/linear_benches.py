"""Check exported seat coverage and sitting height against the pre-existing surface."""

import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

base = Path("build/global-feature-inventory/berkeley")
after = Path("build/global-linear-seating/berkeley")
origin = np.array(
    json.loads((after / "manifest.json").read_bytes())[
        "assembled_origin_east_up_south_m"
    ]
)
grid = Grid()
_, s, _ = load_map(grid, Path(".cache/osm"))
features = [
    f
    for f in s.features
    if f.kind == "bench_way" and grid.polygon.intersects(f.centerline)
]
scenes = [
    trimesh.load(p / "campus.glb", force="scene", process=False) for p in (base, after)
]


def read(scene, select):
    parts = []
    for n in scene.graph.nodes_geometry:
        if not select(n):
            continue
        matrix, key = scene.graph[n]
        m = scene.geometry[key].copy()
        m.apply_transform(matrix)
        parts.append(m)
    return trimesh.util.concatenate(parts) if parts else None


floors = read(
    scenes[0],
    lambda n: (
        n.endswith("_ground")
        or n.rsplit("_", 2)[-2]
        in {
            "concrete",
            "asphalt",
            "pavers",
            "stone",
            "wood",
            "grass",
            "gravel",
            "brick",
        }
    ),
)
samples = []
rows = []
for f in features:
    lo = len(samples)
    for station in np.arange(0.25, f.centerline.length, 0.5):
        pt = f.centerline.interpolate(station)
        if grid.polygon.covers(pt):
            samples.append(pt.coords[0])
    rows.append(
        {
            "way": f.id,
            "material": f.material,
            "length_m": round(f.centerline.length, 2),
            "range": [lo, len(samples)],
        }
    )
xz = np.array(samples) - origin[[0, 2]]
ground = mesh_heights(floors, xz)
for sc, label in zip(scenes, ["old", "new"]):
    for mat in {f.material for f in features}:
        mesh = read(sc, lambda n, material=mat: n.rsplit("_", 2)[-2] == material)
        h = (
            mesh_heights(mesh, xz) - ground
            if mesh is not None
            else np.full(len(xz), np.nan)
        )
        for row in rows:
            if row["material"] != mat:
                continue
            a, b = row["range"]
            v = h[a:b]
            row[label] = int(np.sum((v >= 0.3) & (v <= 0.65)))
            if label == "new":
                row["median_height_above_base_m"] = (
                    float(np.nanmedian(v)) if np.isfinite(v).any() else None
                )
for row in rows:
    a, b = row.pop("range")
    row["probes"] = b - a
best = max(features, key=lambda f: f.centerline.length)
p = best.centerline.interpolate(0.5, normalized=True)
tangent = np.diff(
    [
        best.centerline.interpolate(best.centerline.length / 2 + i).coords[0]
        for i in (-0.25, 0.25)
    ],
    axis=0,
)[0]
tangent /= np.linalg.norm(tangent)
target = np.array(p.coords[0]) - origin[[0, 2]]
eye = target + np.array([tangent[1], -tangent[0]]) * 3.4 + tangent * 1.65
y = mesh_heights(floors, np.array([eye, target]))
(after / "cameras.json").write_text(
    json.dumps(
        [
            {
                "name": best.id,
                "eye": [eye[0], y[0] + 1.7, eye[1]],
                "target": [target[0], y[1] + 0.35, target[1]],
            }
        ]
    )
)
report = {
    "ways": len(rows),
    "length_m": sum(r["length_m"] for r in rows),
    "probes": len(xz),
    "old_in_band": sum(r["old"] for r in rows),
    "new_in_band": sum(r["new"] for r in rows),
    "rows": rows,
}
Path(__file__).with_name("linear-benches-grade.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print({k: v for k, v in report.items() if k != "rows"})
