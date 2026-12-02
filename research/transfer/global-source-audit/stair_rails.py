"""Probe the actual assembled treads and metal at mapped stairways."""

import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

base = Path("build/global-path-canopies/final")
after = Path("build/global-stair-rails/berkeley")
grid = Grid()
origin = np.array(
    json.loads((after / "manifest.json").read_bytes())[
        "assembled_origin_east_up_south_m"
    ]
)
_, scene, _ = load_map(grid, Path(".cache/osm"))
maps = [
    trimesh.load(p / "campus.glb", force="scene", process=False) for p in (base, after)
]


def material_mesh(glb, material):
    meshes = []
    for node in glb.graph.nodes_geometry:
        if node.rsplit("_", 2)[-2] != material:
            continue
        matrix, key = glb.graph[node]
        mesh = glb.geometry[key].copy()
        mesh.apply_transform(matrix)
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


rows = []
pts = []
mats = []
cam = None
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
for f in scene.features:
    if f.kind != "steps":
        continue
    sides = [
        s for s in ("right", "left", "center") if f.tags.get("handrail:" + s) == "yes"
    ]
    specified = bool(sides)
    if not sides and f.tags.get("handrail") == "yes":
        sides = ["right"]
    if not sides:
        continue
    for side in sides:
        line = f.centerline
        d = (f.geometry.area / line.length / 2 - 0.12) * {
            "left": -1,
            "right": 1,
            "center": 0,
        }[side]
        path = line.offset_curve(d) if d else line
        start = len(pts)
        for run in shapely.get_parts(path):
            for s in np.arange(0.24, run.length - 0.20, 0.5):
                p = run.interpolate(s)
                if grid.polygon.contains(p):
                    pts.append(np.array(p.coords[0]) - origin[[0, 2]])
                    mats.append(f.material)
        if len(pts) > start:
            rows.append(
                {
                    "way": f.id,
                    "side": side,
                    "tagged_side": specified,
                    "mapped_level": f.tags.get("level", "0"),
                    "range": [start, len(pts)],
                }
            )
        if specified and cam is None:
            a, b = np.array(line.coords[0]), np.array(line.coords[-1])
            direction = (b - a) / np.linalg.norm(b - a)
            eye = a - direction * 2.8
            mid = (a + b) / 2
            cam = {
                "name": f.id,
                "eye": (
                    [eye[0], float(survey.ground(*eye)) + 1.85, eye[1]] - origin
                ).tolist(),
                "target": (
                    [mid[0], float(survey.ground(*mid)) + 0.65, mid[1]] - origin
                ).tolist(),
            }

pts = np.array(pts)
mats = np.array(mats)
paved = np.empty(len(pts))
for mat in set(mats):
    mask = mats == mat
    paved[mask] = mesh_heights(material_mesh(maps[1], mat), pts[mask])
heights = np.vstack(
    [mesh_heights(material_mesh(glb, "metal"), pts) - paved for glb in maps]
)
for row in rows:
    a, b = row.pop("range")
    rel = heights[:, a:b]
    row["probes"] = b - a
    row["within_0_65_to_1_2_m"] = [int(g.sum()) for g in ((rel >= 0.65) & (rel <= 1.2))]
covered = (heights >= 0.65) & (heights <= 1.2)
report = {
    "flights": len({r["way"] for r in rows}),
    "probes": len(pts),
    "multi_level_probes": sum(r["probes"] for r in rows if r["mapped_level"] != "0"),
    "no_pavement_hit": int((~np.isfinite(paved)).sum()),
    "no_metal_above_known_pavement": int(
        (np.isfinite(paved) & ~np.isfinite(heights[1])).sum()
    ),
    "finite_outside_height_band": int((np.isfinite(heights[1]) & ~covered[1]).sum()),
    "before_after_hits": covered.sum(axis=1).tolist(),
    "after_median_above_pavement_m": float(np.median(heights[1, covered[1]])),
    "rows": rows,
}
Path(__file__).with_name("stair-rails-grade.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
(after / "cameras.json").write_text(json.dumps([cam]))
print({k: v for k, v in report.items() if k != "rows"})
