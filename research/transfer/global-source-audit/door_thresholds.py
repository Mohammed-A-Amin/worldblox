"""Check lowest exported door-frame vertices against the adjacent paved surface."""

import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

old = Path("build/global-stair-rails/berkeley")
new = Path("build/global-door-thresholds/berkeley")
manifest = json.loads((new / "manifest.json").read_bytes())
origin = np.array(manifest["assembled_origin_east_up_south_m"])
_, s, _ = load_map(Grid(), Path(".cache/osm"))
doors = {d.node: d for ds in s.entrances.values() for d in ds}
ways = {f.id: f for f in s.features}
scenes = [
    trimesh.load(folder / "campus.glb", force="scene", process=False)
    for folder in (old, new)
]


def geometry(scene, node):
    transform, name = scene.graph[node]
    mesh = scene.geometry[name].copy()
    mesh.apply_transform(transform)
    return mesh


surfaces = {}
rows = []
cameras = []
for f in manifest["features"]:
    records = [
        d
        for piece in f["pieces"]
        for d in piece.get("mapped_doors", [])
        if "threshold_approach_way" in d
    ]
    if not records:
        continue
    verts = []
    for scene in scenes:
        pieces = [
            geometry(scene, node).vertices
            for node in scene.graph.nodes_geometry
            if node.startswith(f["owner"] + "_" + f["id"].replace(":", "_") + "_")
            and node.endswith("_mapped_doors")
        ]
        verts.append(np.vstack(pieces) + origin)
    for record in records:
        d = doors[record["osm_node"]]
        way = ways[record["threshold_approach_way"]]
        if way.material not in surfaces:
            surfaces[way.material] = trimesh.util.concatenate(
                [
                    geometry(scenes[-1], n)
                    for n in scenes[-1].graph.nodes_geometry
                    if n.rsplit("_", 2)[-2] == way.material
                ]
            )
        probe = d.origin + 0.08 * d.normal
        surface = (
            mesh_heights(surfaces[way.material], np.array([probe - origin[[0, 2]]]))[0]
            + origin[1]
        )
        if not np.isfinite(surface):
            raise ValueError("No pavement at mapped entrance")
        offsets = []
        for xyz in verts:
            delta = xyz[:, [0, 2]] - d.origin
            keep = (abs(delta @ d.axis) <= d.width / 2 + 0.08) & (
                abs(delta @ d.normal) <= 0.17
            )
            offsets.append(float(xyz[keep, 1].min() - surface))
        rows.append(
            {
                "building": f["id"],
                "name": f["name"],
                "door": d.node,
                "way": way.id,
                "kind": way.kind,
                "sill_minus_pavement_m": offsets,
            }
        )
        pos = d.origin + 2.7 * d.normal + 0.7 * d.axis
        cameras.append(
            (
                abs(offsets[0]),
                {
                    "name": str(d.node),
                    "eye": ([pos[0], surface + 1.65, pos[1]] - origin).tolist(),
                    "target": (
                        [d.origin[0], surface + 0.65, d.origin[1]] - origin
                    ).tolist(),
                },
            )
        )
errors = np.abs([r["sill_minus_pavement_m"] for r in rows])
report = {
    "doors": len(rows),
    "buildings": len({r["building"] for r in rows}),
    "median_abs_m": np.median(errors, axis=0).tolist(),
    "max_abs_m": errors.max(axis=0).tolist(),
    "rows": rows,
}
Path(__file__).with_name("door-thresholds-grade.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
(new / "cameras.json").write_text(json.dumps([max(cameras, key=lambda x: x[0])[1]]))
print({k: v for k, v in report.items() if k != "rows"})
