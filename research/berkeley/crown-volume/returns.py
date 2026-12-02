"""Extract actual 3D multi-return vegetation proxies around fixed E11 centers."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import laspy
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, _fingerprint, _mercator

HERE = Path(__file__).resolve().parent
DATA = {
    "berkeley": ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"),
    "oakland": ("CA_AlamedaCo_2_2021", "ARRA-CA_SanFranCoast_2010"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_crowns(region):
    base = json.loads((HERE.parent / "crown-fitting" / (region + ".json")).read_bytes())
    path = Path("build/crown-fitting") / (region + "-center.glb")
    if digest(path) != base["gltf_sha256"]["center"]:
        raise ValueError("Changed control crowns")
    scene = trimesh.load(path, force="scene", process=False)
    ids = sorted(k for k in scene.geometry if not k.endswith("_trunk"))
    xy = np.asarray([[float(v) for v in k.split(":")[1:]] for k in ids])
    radii = np.array(
        [
            np.linalg.norm(scene.geometry[k].vertices[:, [0, 2]] - pt, axis=1).max()
            for k, pt in zip(ids, xy)
        ]
    )
    return base, Grid(base["bounds_wsen"]), scene, ids, xy, radii


def extract(region, cache, output):
    receipt, grid, _, ids, xy, radii = load_crowns(region)
    output.mkdir(parents=True, exist_ok=True)
    tree = cKDTree(xy)
    bounds = np.c_[xy - 1.5 * radii[:, None], xy + 1.5 * radii[:, None]]
    lon0, lat0 = grid.lonlat(bounds[:, 0], bounds[:, 3])
    lon1, lat1 = grid.lonlat(bounds[:, 2], bounds[:, 1])
    minx, miny = _mercator(lon0, lat0)
    maxx, maxy = _mercator(lon1, lat1)
    index = shapely.STRtree(shapely.box(minx, miny, maxx, maxy))
    summary = {
        "region": region,
        "baseline_sha256": receipt["gltf_sha256"]["center"],
        "ids": ids,
        "flights": {},
    }
    for label, dataset in zip(("primary_lidar", "evaluation_only_lidar"), DATA[region]):
        tick = perf_counter()
        src = json.loads(
            (
                cache / "derived" / _fingerprint(grid) / dataset / "source.json"
            ).read_bytes()
        )
        fingerprint = hashlib.sha256(
            json.dumps(src["raw_sha256"], sort_keys=True).encode()
        ).hexdigest()
        if fingerprint != receipt["survey"][label]:
            raise ValueError("Raw source manifest changed")
        raw = cache / "raw" / dataset
        spec = json.loads((raw / "ept.json").read_bytes())
        cube = spec["bounds"]
        if spec["srs"]["horizontal"] != "3857" and spec["srs"]["horizontal"] != 3857:
            raise ValueError("Unexpected raw XY CRS")
        obs = []
        nodes = 0
        eligible = 0
        classes = Counter()
        for rel, val in sorted(src["raw_sha256"].items()):
            if not rel.endswith(".laz"):
                continue
            depth, col, row, _ = map(int, Path(rel).stem.split("-"))
            step = (cube[3] - cube[0]) / (2**depth)
            xmin, ymin = cube[0] + col * step, cube[1] + row * step
            if not len(index.query(shapely.box(xmin, ymin, xmin + step, ymin + step))):
                continue
            data = (raw / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != val:
                raise ValueError(f"Changed raw node {rel}")
            cloud = laspy.read(io.BytesIO(data), laz_backend=laspy.LazBackend.Lazrs)
            nodes += 1
            category = np.asarray(cloud.classification)
            keep = ~np.asarray(cloud.withheld, dtype=bool) & (
                np.isin(category, [3, 4, 5])
                | ((category == 1) & (np.asarray(cloud.number_of_returns) > 1))
            )
            if not keep.any():
                continue
            lon = np.degrees(np.asarray(cloud.x)[keep] / GEODETIC_RADIUS)
            lat = np.degrees(
                np.arctan(np.sinh(np.asarray(cloud.y)[keep] / GEODETIC_RADIUS))
            )
            x, z = grid.project(lon, lat)
            dist, i = tree.query(np.c_[x, z], distance_upper_bound=1.5 * radii.max())
            near = i < len(ids)
            near[near] = dist[near] <= 1.5 * radii[i[near]]
            eligible += int(near.sum())
            if near.any():
                labels, ns = np.unique(category[keep][near], return_counts=True)
                classes.update(dict(zip(map(int, labels), map(int, ns))))
                obs.append(
                    np.column_stack(
                        [i[near], x[near], np.asarray(cloud.z)[keep][near], z[near]]
                    ).astype(np.float32)
                )
        points = np.vstack(obs) if obs else np.empty((0, 4), dtype=np.float32)
        path = output / (label + ".npy")
        np.save(path, points)
        summary["flights"][label] = {
            "dataset": dataset,
            "sha256": fingerprint,
            "source_nodes": src["nodes"],
            "overlapping_verified_nodes": nodes,
            "source_classes_with_halo": src["classes_with_halo"],
            "assigned_to_fixed_crowns": eligible,
            "assigned_classes": dict(classes),
            "extracted_sha256": digest(path),
            "seconds": perf_counter() - tick,
        }
        print(region, label, nodes, eligible, flush=True)
    write_json(output / "sources.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", choices=DATA)
    p.add_argument("--cache", default=Path(".cache/worldblox/survey"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    extract(a.region, a.cache, a.output)
