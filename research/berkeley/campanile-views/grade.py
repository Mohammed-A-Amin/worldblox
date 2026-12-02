"""Compare ground-registered drone controls and points to the reserved 2018 airborne survey."""

import io
import json
import struct
from pathlib import Path

import laspy
import numpy as np
import shapely
from register import HERE, OUT, SURVEYS, sha
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, HALO, _intersects, _mercator

OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
EVAL = "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"


def footprint():
    elems = json.loads(OSM.read_bytes())["elements"]
    n = {e["id"]: e for e in elems if e["type"] == "node"}
    w = next(e for e in elems if e["type"] == "way" and e["id"] == 24024507)
    ring = np.array([Grid().project(n[i]["lon"], n[i]["lat"]) for i in w["nodes"]])
    ring[:, 1] *= -1
    return Polygon(ring), w["tags"]


def ground_z(poly):
    with np.load(SURVEYS / "CA_AlamedaCo_3_2021/raster.npz") as im:
        a = im["ground"]
    xmin, ymin, xmax, ymax = poly.buffer(5).bounds
    xx, yy = np.meshgrid(
        np.arange(int(xmin), int(xmax) + 1), np.arange(int(ymin), int(ymax) + 1)
    )
    keep = shapely.contains_xy(
        poly.buffer(5).difference(poly.buffer(1)), xx + 0.5, yy + 0.5
    )
    v = a[-yy[keep] - 1 + HALO, xx[keep] + HALO]
    v = v[np.isfinite(v)]
    return float(np.median(v)), len(v)


def photo_points(reg):
    data = (OUT / "points").read_bytes()
    n = struct.unpack_from("<Q", data)[0]
    xyz = np.empty((n, 3))
    offset = 8
    for i in range(n):
        vals = struct.unpack_from("<Q3d3BdQ", data, offset)
        xyz[i] = vals[1:4]
        offset += 51 + 8 * vals[-1]
    if offset != len(data):
        raise ValueError("Invalid COLMAP track data")
    return (
        reg["scale_m_per_local_unit"] * (xyz @ np.array(reg["rotation_row_major"]))
        + reg["translation_m"]
    )


def independent(poly):
    raw = Path(".cache/worldblox/survey/raw") / EVAL
    meta = json.loads((SURVEYS / EVAL / "source.json").read_bytes())
    cub = json.loads((raw / "ept.json").read_bytes())["bounds"]
    x0, y0, x1, y1 = poly.bounds
    lon, lat = Grid().lonlat(np.array([x0, x1]), -np.array([y0, y1]))
    x, y = _mercator(lon, lat)
    bounds = (min(x), min(y), max(x), max(y))
    selected = []
    files = {}
    for file, expected in meta["raw_sha256"].items():
        p = raw / file
        if p.suffix != ".laz" or not _intersects(p.stem, bounds, cub):
            continue
        if sha(p) != expected:
            raise ValueError("Survey digest mismatch")
        files[file] = expected
        cloud = laspy.read(
            io.BytesIO(p.read_bytes()), laz_backend=laspy.LazBackend.Lazrs
        )
        mask = (
            ~np.asarray(cloud.withheld, dtype=bool)
            & np.isin(np.asarray(cloud.classification), [1, 6])
            & (np.asarray(cloud.return_number) == 1)
        )
        x, z = Grid().project(
            np.degrees(np.asarray(cloud.x)[mask] / GEODETIC_RADIUS),
            np.degrees(np.arctan(np.sinh(np.asarray(cloud.y)[mask] / GEODETIC_RADIUS))),
        )
        xyz = np.column_stack([x, -z, np.asarray(cloud.z)[mask]])
        selected.append(xyz[shapely.contains_xy(poly, x, -z)])
    return np.vstack(selected), files


def residual(values):
    return (
        {
            "n": len(values),
            "median_m": float(np.median(values)),
            "p90_m": float(np.quantile(values, 0.9)),
            "count_within_m": {
                str(t): int(np.sum(values <= t)) for t in (0.5, 1, 2, 5)
            },
        }
        if len(values)
        else {"n": 0}
    )


def run():
    reg = json.loads((HERE / "fit.json").read_bytes())
    if reg["labels_sha256"] != sha(HERE / "labels.json") or reg["source_sha256"][
        "points"
    ] != sha(OUT / "points"):
        raise ValueError("Changed sealed registration")
    poly, tags = footprint()
    floor, floor_n = ground_z(poly)
    src = photo_points(reg)
    crop = src[
        (src[:, 2] >= floor + 25)
        & shapely.contains_xy(poly.buffer(6), src[:, 0], src[:, 1])
    ]
    truth, files = independent(poly.buffer(2))
    truth = truth[truth[:, 2] >= floor + 25]
    dist = cKDTree(crop).query(truth)[0]
    bands = {}
    for name, lo, hi in [
        ("shaft_25_to_55", 25, 55),
        ("upper_55_to_75", 55, 75),
        ("high_ge75", 75, np.inf),
    ]:
        ref = (truth[:, 2] >= floor + lo) & (truth[:, 2] < floor + hi)
        ph = (crop[:, 2] >= floor + lo) & (crop[:, 2] < floor + hi)
        bands[name] = {
            "photo_points": int(ph.sum()),
            "independent_to_photo": residual(dist[ref]),
        }
    apex = np.asarray(reg["tower"]["finial_tip"]["world_east_north_navd88_m"])
    highest = truth[np.argmax(truth[:, 2])]
    top = {
        "estimated_height_above_nearby_ground_m": float(apex[2] - floor),
        "mapped_height_tag_m": float(tags["height"]),
        "apex_to_mapped_footprint_center_xy_m": float(
            poly.centroid.distance(Point(apex[:2]))
        ),
        "apex_inside_mapped_footprint": bool(poly.contains(Point(apex[:2]))),
        "highest_sampled_2018_return_xyz": highest.tolist(),
        "apex_above_highest_2018_return_m": float(apex[2] - highest[2]),
        "apex_to_highest_2018_return_xy_m": float(
            np.linalg.norm(apex[:2] - highest[:2])
        ),
    }
    obj = {
        "fit_sha256": sha(HERE / "fit.json"),
        "cloud_protocol_sha256": sha(HERE / "cloud-protocol.md"),
        "cloud_source_count": len(src),
        "kept_ge25m_photo_points": len(crop),
        "reference_dataset": EVAL,
        "used_raw_nodes": files,
        "mapped_way": "w24024507",
        "map_sha256": sha(OSM),
        "mapped_footprint_center_xy": list(poly.centroid.coords[0]),
        "nearby_ground_navd88_m": floor,
        "nearby_ground_cells": floor_n,
        "top": top,
        "height_bands": bands,
        "all_2018_to_photo": residual(dist),
    }
    (HERE / "results.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    print(top, bands, obj["all_2018_to_photo"], flush=True)


if __name__ == "__main__":
    run()
