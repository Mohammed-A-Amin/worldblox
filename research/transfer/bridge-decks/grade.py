"""Measure the actual exported paving, ground and adjoining walkway on identical survey cells."""

import json, sys, re
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Polygon
from worldblox.grid import Grid
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def grade(before, after, data):
    frame = json.loads((data / "frame.json").read_bytes())
    center, axis, cross = map(
        np.array, (frame["center"], frame["axis"], frame["across"])
    )
    ref = json.loads((after / "sources.json").read_bytes())["map"][
        "survey_bridge_trial"
    ][frame["feature"]]
    lo, hi = ref["lateral_limits_m"]
    half = frame["length_m"] / 2

    def coords(t, w):
        return center + t[:, None] * axis + w[:, None] * cross

    box = Polygon(
        coords(
            np.array([-half - 4, half + 4, half + 4, -half - 4]),
            np.array([lo - 3, lo - 3, hi + 3, hi + 3]),
        )
    )
    results = []
    for folder in (before, after):
        manifest = json.loads((folder / "manifest.json").read_bytes())
        scene = trimesh.load_scene(folder / "campus.glb", process=False)
        tiles = {
            t.key
            for t in Grid(manifest["bounds_wsen"]).tiles()
            if box.intersects(t.polygon)
        }
        nodes = [n for n in scene.graph.nodes_geometry if n[:7] in tiles]
        origin = np.array(manifest["assembled_origin_east_up_south_m"])
        walk = _world_mesh(
            scene,
            [
                n
                for n in nodes
                if n.endswith("_ground")
                or re.search(r"_(pavers|asphalt|gravel|concrete|brick|wood)_\d+$", n)
            ],
            origin,
        )
        pavers = _world_mesh(
            scene, [n for n in nodes if f"_{frame['material']}_" in n], origin
        )
        row = dict(package=folder.name, grades={})
        for group in ["support", "surface"]:
            a = np.load(data / f"older-{group}.npy")
            a = a[
                (abs(a[:, 0]) < half - 0.5)
                & (a[:, 1] > lo + 0.25)
                & (a[:, 1] < hi - 0.25)
            ]
            cell = np.floor(a[:, :2])
            _, idx = np.unique(cell, axis=0, return_inverse=True)
            bins = np.argsort(idx)
            q = np.array(
                [
                    np.median(a[g], axis=0)
                    for g in np.split(bins, np.where(np.diff(idx[bins]))[0] + 1)
                    if len(g)
                ]
            )
            if not len(q):
                continue
            xy = coords(q[:, 0], q[:, 1])
            p = mesh_heights(pavers, xy)
            z = mesh_heights(walk, xy)
            err = abs(z - q[:, 2])
            row["grades"][group] = dict(
                cells=len(q),
                walk_mean_m=float(np.nanmean(err)),
                walk_median_m=float(np.nanmedian(err)),
                walk_within25cm=int(sum(err <= 0.25)),
                paved_cells=int(np.isfinite(p).sum()),
                paved_within25cm=int(sum(abs(p - q[:, 2]) <= 0.25)),
            )
        t = np.linspace(-half - 3, half + 3, 151)
        row["lanes"] = []
        for w in (-1, 0, 1):
            z = mesh_heights(walk, coords(t, np.full(len(t), w)))
            d = abs(np.diff(z))
            i = np.nanargmax(d)
            row["lanes"].append(
                dict(
                    lateral_m=w,
                    max_step_m=float(d[i]),
                    station_m=float(t[i]),
                    changes_over15cm=int(sum(d > 0.15)),
                )
            )
        results.append(row)
    return results


if __name__ == "__main__":
    print(json.dumps(grade(*map(Path, sys.argv[1:])), indent=2))
