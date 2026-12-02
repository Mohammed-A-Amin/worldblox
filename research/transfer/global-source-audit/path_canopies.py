"""Grade mapped route headroom using both assembled GLBs and actual pavement triangles."""

import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

base = Path("build/global-domes/final")
new = Path("build/global-path-canopies/final")
info = json.loads((new / "manifest.json").read_bytes())
origin = np.array(info["assembled_origin_east_up_south_m"])
grid = Grid(info["bounds_wsen"])
buildings, scenery, _ = load_map(grid, Path(".cache/osm"))
polys = {i: p for i, p, t in buildings}
routes = {f.id: f for f in scenery.features if f.kind == "road"}
scenes = [
    trimesh.load(p / "campus.glb", force="scene", process=False) for p in [base, new]
]


def geometry(scene, node):
    matrix, key = scene.graph[node]
    m = scene.geometry[key].copy()
    m.apply_transform(matrix)
    return m


rows = []
cameras = []
for f in info["features"]:
    data = f["pieces"][0].get("open_canopy")
    if not data:
        continue
    fid = f["id"]
    node = f["owner"] + "_" + fid + "_0_0_0_building"
    meshes = [geometry(s, node) for s in scenes]
    rows_for_roof = []
    for wid in data["pedestrian_ways"]:
        way = routes[wid]
        lines = way.centerline.intersection(polys[fid].buffer(-0.25))
        pavement = trimesh.util.concatenate(
            [
                geometry(scenes[1], n)
                for n in scenes[1].graph.nodes_geometry
                if n.rsplit("_", 2)[-2] == way.material
            ]
        )
        for line in getattr(lines, "geoms", [lines]):
            if line.geom_type != "LineString" or line.length < 1:
                continue
            stations = np.arange(0.5, line.length, 1.0)
            xy = (
                np.array([line.interpolate(v).coords[0] for v in stations])
                - origin[[0, 2]]
            )
            ground = mesh_heights(pavement, xy)
            valid = np.isfinite(ground)
            xy = xy[valid]
            if not len(xy):
                continue
            ground = ground[valid]
            points = np.column_stack((xy[:, 0], ground + 1.7, xy[:, 1]))

            flipped = meshes[1].copy()
            flipped.vertices[:, 1] *= -1
            flipped.invert()
            clear = -mesh_heights(flipped, xy) - ground
            rows_for_roof.append(
                {
                    "way": wid,
                    "stations": len(xy),
                    "inside_old_shell": int(meshes[0].contains(points).sum()),
                    "inside_new_shell": int(meshes[1].contains(points).sum()),
                    "headroom_range_m": [float(clear.min()), float(clear.max())],
                    "max_roof_top_change_m": float(
                        np.max(
                            abs(
                                mesh_heights(meshes[0], xy)
                                - mesh_heights(meshes[1], xy)
                            )
                        )
                    ),
                }
            )
            if len(xy) >= 4:
                for oriented in (xy, xy[::-1]):
                    start = oriented[0]
                    ahead = oriented[1] - start
                    ahead /= np.linalg.norm(ahead)
                    eye_xz = start - 4 * ahead
                    eye_point = Point(eye_xz + origin[[0, 2]])
                    if not grid.polygon.contains(eye_point) or any(p.contains(eye_point) for p in polys.values()):
                        continue
                    pavement_y = mesh_heights(pavement, np.array([eye_xz]))[0]
                    if np.isfinite(pavement_y):
                        eye = [eye_xz[0], pavement_y + 1.7, eye_xz[1]]
                        dest = oriented[min(6, len(oriented) - 1)]
                        target = [dest[0], float(mesh_heights(pavement,np.array([dest]))[0]) + 1.7, dest[1]]
                        cameras.append((line.length, {"name":fid,"eye":eye,"target":target}))
    rows.append({"roof": fid, "paths": rows_for_roof})
(new / "cameras.json").write_text(json.dumps([max(cameras, key=lambda v: v[0])[1]]))
Path(__file__).with_name("path-canopies-grade.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
print(rows)
