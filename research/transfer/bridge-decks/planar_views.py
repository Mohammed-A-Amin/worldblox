"""Choose walking cameras on mapped paths using only construction-ranked hosts and exported visibility."""

from pathlib import Path
import sys, json
import numpy as np
import trimesh
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def cameras(folder):
    m = json.loads((folder / "manifest.json").read_bytes())
    g = Grid(m["bounds_wsen"])
    origin = np.array(m["assembled_origin_east_up_south_m"])
    scene = trimesh.load_scene(folder / "campus.glb", process=False)
    shapes, sc, _ = load_map(g, Path(".cache/osm"))
    poly = {k: p for k, p, _ in shapes}
    hosts = [
        f
        for f in m["features"]
        if any(
            p.get("planar_shell_selection", {}).get("status") == "selected"
            for p in f["pieces"]
        )
    ]

    def rank(f):
        p = f["pieces"][0]["planar_shell_selection"]["primary_p90_m"]
        return p[0] - p[1]

    cams = []
    for f in sorted(hosts, key=lambda f: (not bool(f["name"]), -rank(f))):
        if f["id"] == "w24025027":
            continue
        shape = poly[f["id"]]
        area = shape.buffer(65)
        tiles = {t.key for t in g.tiles() if t.polygon.intersects(area)}
        nodes = [n for n in scene.graph.nodes_geometry if n[:7] in tiles]
        shellnames = [
            n for n in nodes if "_" + f["id"] + "_" in n and n.endswith("_building")
        ]
        shell = _world_mesh(scene, shellnames, origin)
        floor = _world_mesh(scene, [n for n in nodes if n.endswith("_ground")], origin)
        # Build nearby scene geometry so intervening trees, facades and structures can occlude a view.
        others = []
        bounds = np.array(area.bounds).reshape(2, 2)
        for n in nodes:
            if n in shellnames:
                continue
            body = _world_mesh(scene, [n], origin)
            tri = body.triangles[:, :, [0, 2]]
            take = ((tri.min(axis=1) < bounds[1]) & (tri.max(axis=1) > bounds[0])).all(
                axis=1
            )
            if take.any():
                others.append(
                    body.submesh([np.flatnonzero(take)], append=True, repair=False)
                )
        obstacles = trimesh.util.concatenate(others)
        options = []
        desired = np.clip(np.sqrt(shape.area) * 0.6, 12, 32)
        for i in sc.index.query(area, predicate="intersects"):
            way = sc.features[i]
            if (
                way.kind != "road"
                or way.tags.get("highway") not in ("footway", "path", "pedestrian")
                or way.centerline is None
            ):
                continue
            for t in np.arange(1, way.centerline.length, 6):
                eye2 = way.centerline.interpolate(t)
                if area.covers(eye2) and not shape.covers(eye2):
                    dist = shape.distance(eye2)
                    if 8 < dist < 45:
                        options.append((abs(desired - dist), eye2))
        for _, eye2 in sorted(options, key=lambda a: a[0])[:80]:
            eye2 = np.array(eye2.coords[0])
            base = mesh_heights(floor, eye2[None, :])[0]
            near = shape.exterior.interpolate(shape.exterior.project(Point(eye2)))
            xy = np.array(near.coords[0])
            direction = xy - eye2
            direction /= np.linalg.norm(direction)
            h = mesh_heights(shell, (xy + direction * 0.5)[None, :])[0]
            if not np.isfinite(base + h):
                continue
            eye = np.r_[eye2[0], base + 1.65, eye2[1]]
            target = np.r_[xy[0], max(base + 2, h - 1.4), xy[1]]
            d = target - eye
            dist = np.linalg.norm(d)
            hits, _, _ = obstacles.ray.intersects_location(
                [eye], [d / dist], multiple_hits=False
            )
            if len(hits) and np.linalg.norm(hits[0] - eye) < dist - 0.4:
                continue
            cams.append(
                dict(
                    feature=f["id"],
                    name=f.get("name"),
                    eye=(eye - origin).tolist(),
                    target=(target - origin).tolist(),
                )
            )
            break
        if len(cams) == 4:
            break
    (folder / "cameras.json").write_text(json.dumps(cams, indent=2))
    print([c["name"] or c["feature"] for c in cams])


if __name__ == "__main__":
    cameras(Path(sys.argv[1]))
