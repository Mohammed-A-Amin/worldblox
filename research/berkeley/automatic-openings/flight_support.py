"""Measure actual aerial returns near the two long Hilgard wall planes in vertical coordinates."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import laspy
import numpy as np

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import (
    GEODETIC_RADIUS,
    PRIMARY,
    _intersects,
    _mercator,
    prepare_survey,
)


def load_points(grid, poly, dataset=PRIMARY):
    raw = Path(".cache/worldblox/survey/raw") / dataset
    xmin, zmin, xmax, zmax = poly.buffer(4).bounds
    lon, lat = grid.lonlat(np.array([xmin, xmax]), np.array([zmin, zmax]))
    x, y = _mercator(lon, lat)
    bbox = x.min() - 0.2, y.min() - 0.2, x.max() + 0.2, y.max() + 0.2
    cube = json.loads((raw / "ept.json").read_bytes())["bounds"]
    paths = sorted(
        p for p in (raw / "ept-data").glob("*.laz") if _intersects(p.stem, bbox, cube)
    )

    def crop(path):
        cloud = laspy.read(path)
        xx, yy = np.asarray(cloud.x), np.asarray(cloud.y)
        include = (
            (xx >= bbox[0])
            & (xx <= bbox[2])
            & (yy >= bbox[1])
            & (yy <= bbox[3])
            & ~np.asarray(cloud.withheld, dtype=bool)
            & ~np.isin(np.asarray(cloud.classification), [2, 7, 18])
        )
        lon = np.degrees(xx[include] / GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(yy[include] / GEODETIC_RADIUS)))
        x, z = grid.project(lon, lat)
        return np.column_stack([x, z, np.asarray(cloud.z)[include]])

    with ThreadPoolExecutor(max_workers=4) as pool:
        pts = np.concatenate(list(pool.map(crop, paths)), axis=0)
    return pts, len(paths)


def audit():
    grid = Grid()
    buildings, _, _ = load_map(grid, Path(".cache/osm"))
    poly = next(p for i, p, t in buildings if i == "w24025040")
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    points, nodes = load_points(grid, poly)
    out = []
    vertices = np.asarray(poly.simplify(0.25).exterior.coords)
    for a, b in pairwise(vertices):
        length = np.linalg.norm(b - a)
        if length < 30:
            continue
        axis = (b - a) / length
        normal = np.array([axis[1], -axis[0]])
        delta = points[:, :2] - a
        station = delta @ axis
        offset = delta @ normal
        # One ground reference for every station, sampled half a metre from the mapped edge.
        wall = a + station[:, None] * axis
        height = points[:, 2] - survey.ground(wall[:, 0], wall[:, 1])
        # Equal physical areas: use complete cells across the middle storeys only.
        support = []
        for center in (-2, -1, 0, 1, 2):
            good = (
                (station >= 0)
                & (station < np.floor(length))
                & (height >= 2)
                & (height < 12)
                & (np.abs(offset - center) < 0.5)
            )
            bins, _, _ = np.histogram2d(
                station[good],
                height[good],
                bins=(
                    np.arange(0, np.floor(length) + 0.1, 0.5),
                    np.arange(2, 12.1, 0.5),
                ),
            )
            support.append(
                {
                    "normal_offset_m": center,
                    "returns": int(good.sum()),
                    "occupied_0_5m_cells": int((bins > 0).sum()),
                    "cells": int(bins.size),
                    "occupied_fraction": float((bins > 0).mean()),
                }
            )
        out.append(
            {
                "a": a.tolist(),
                "b": b.tolist(),
                "wall_length_m": float(length),
                "normal_direction_east_south": normal.tolist(),
                "support": support,
            }
        )
    return {
        "primary_snapshot": survey.provenance["primary_lidar"][
            "snapshot_manifest_sha256"
        ],
        "candidate_ept_nodes": nodes,
        "non_ground_nonnoise_nonwithheld_points_in_object_bounds_plus_halo": len(
            points
        ),
        "walls": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(), indent=2, sort_keys=True) + "\n")
