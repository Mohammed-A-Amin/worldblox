"""Check registered opening depths, courtyard and street-relative heights on the finished GLBs."""

from pathlib import Path
import sys, json
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def run(folders):
    meta = json.loads((folders[-1] / "sources.json").read_bytes())[
        "dated_elevation_trial"
    ]
    rec = meta["design_record"]
    floor = meta["east_sidewalk_m"]
    roof = meta["roof_elevation_m"]
    rows = []
    for folder in folders:
        scene = trimesh.load_scene(folder / "campus.glb", process=False)
        m = json.loads((folder / "manifest.json").read_bytes())
        origin = np.array(m["assembled_origin_east_up_south_m"])
        nodes = [
            n for n in scene.graph.nodes_geometry if "_" + rec["feature"] + "_" in n
        ]
        host = _world_mesh(scene, nodes, origin)
        terrain = _world_mesh(
            scene,
            [n for n in scene.graph.nodes_geometry if n.endswith("_ground")],
            origin,
        )
        court = float(mesh_heights(host, np.array([meta["courtyard_center"]]))[0])
        row = dict(
            package=folder.name,
            courtyard_height_above_sidewalk_m=court - floor,
            peak_above_sidewalk_m=float(host.bounds[1, 1] - floor),
            facades={},
        )
        for e in rec["elevations"]:
            f = meta["facades"][e["side"]]
            left, axis, normal = map(np.array, (f["left"], f["axis"], f["normal"]))
            faces = []
            frames = []
            styles = []
            n = f["length_m"]
            for group in [
                *e["groups"],
                *[dict(v, style="loggia") for v in e.get("loggias", [])],
            ]:
                count = group.get("subdivide", 1)
                for a, b in group["bays"]:
                    for i in range(count):
                        x0 = a + i * (b - a) / count + (1.4 if i else 0)
                        x1 = (
                            a
                            + (i + 1) * (b - a) / count
                            - (1.4 if i + 1 < count else 0)
                        )
                        for y0, y1 in group["rows"]:
                            styles.append(group["style"])
                            z = roof - ((y0 + 0.7 * (y1 - y0)) - e["roof_y"]) * rec[
                                "roof_above_east_midpoint_m"
                            ] / (e["grade_mid_y"] - e["roof_y"])
                            for frac, items in ((0.19, faces), (0.5, frames)):
                                xy = (
                                    left
                                    + (
                                        (x0 + frac * (x1 - x0) - e["left"])
                                        / (e["right"] - e["left"])
                                        * n
                                    )
                                    * axis
                                    + normal
                                )
                                items.append([xy[0], z, xy[1]])

            def raydepth(points):
                pts = np.array(points)
                out = np.full(len(pts), np.nan)
                h, ids, _ = host.ray.intersects_location(
                    pts,
                    np.tile([-normal[0], 0, -normal[1]], (len(pts), 1)),
                    multiple_hits=False,
                )
                if len(ids):
                    out[ids] = 1 - np.linalg.norm(h - pts[ids], axis=1)
                return out

            glass, framing = map(raydepth, (faces, frames))
            endpoints = np.stack([left, left + axis * n]) + 2 * normal
            heights = host.bounds[1, 1] - mesh_heights(terrain, endpoints)
            deep = np.isin(styles, ["loggia", "entrance"])
            row["facades"][e["side"]] = dict(
                samples=len(faces),
                deep_samples=int(deep.sum()),
                inner_back_at_estimated_depth=int(sum(abs(glass[deep] + 0.94) < 0.015)),
                glazing_at_inferred_depth=int(sum(abs(glass - 0.032) < 0.012)),
                framing_forward_of_panel=int(sum(framing - glass > 0.04)),
                endpoint_roof_heights_m=heights.tolist(),
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(run(list(map(Path, sys.argv[1:]))), indent=2))
