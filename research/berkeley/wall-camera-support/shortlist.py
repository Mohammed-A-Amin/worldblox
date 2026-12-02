"""Build shared station-level image pairs from 2021 wall fits and positions alone."""

import gzip
import json
import re
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import LineString
from metadata import HERE, COMMONS
from worldblox.grid import Grid
from worldblox.mapdata import load_map

WALL = HERE.parent / "wall-observability"
WOUT = Path("build/wall-observability")
KARTA = HERE.parent / "kartaview-camera-metadata.json.gz"
OMIT = re.compile(
    r"interior|lecture|auditorium|portrait|painting|manuscript|diagram|blueprint|drawing|map of|tape library|trophy|tour guide|\bplan\b|\bcrest\b|cropped|seacology|renovation|under construction",
    re.I,
)


def num(v):
    try:
        return float(Fraction(str(v)))
    except (ValueError, ZeroDivisionError):
        return None


def image_sources(grid):
    inv = json.loads(COMMONS.read_bytes())["files"]
    extra = json.loads((HERE / "commons-camera-metadata.json").read_bytes())
    rows = []
    counts = {"commons_inventory": len(inv), "commons_metadata_returned": len(extra)}
    for title, r in extra.items():
        v = inv[title]
        if (
            not v["recognized_license_metadata"]
            or v["mime"] != "image/jpeg"
            or OMIT.search(title)
        ):
            continue
        ex = r["exif"]
        ext = r["extended"]
        pair = None
        if "GPSLatitude" in ex and "GPSLongitude" in ex:
            pair = (ex["GPSLongitude"], ex["GPSLatitude"], "embedded_camera")
        elif r["camera_template"] and "GPSLatitude" in ext and "GPSLongitude" in ext:
            pair = (ext["GPSLongitude"], ext["GPSLatitude"], "declared_camera")
        if pair is None:
            continue
        lon, lat = num(pair[0]), num(pair[1])
        if lon is None or lat is None or not -123 < lon < -121 or not 37 < lat < 39:
            continue
        heading = (
            num(ex.get("GPSImgDirection"))
            if ex.get("GPSImgDirectionRef") == "T"
            else None
        )
        rows.append(
            {
                "id": title,
                "kind": "commons",
                "source": pair[2],
                "heading_deg": heading,
                "xy": np.array(grid.project(lon, lat), float).tolist(),
                "target_features": [g["feature_id"] for g in v["building_links"]],
                "sha1": v["sha1"],
                "focal35": num(ex.get("FocalLengthIn35mmFilm")),
                "camera": ex.get("Model"),
            }
        )
    counts["commons_exterior_likely_jpeg_with_camera_location"] = len(rows)
    k = json.loads(gzip.decompress(KARTA.read_bytes()))
    counts["kartaview_inventory"] = len(k["rows"])
    for rr in k["rows"]:
        r = dict(zip(k["columns"], rr))
        if not r["shotDate"] < "2019" or (yaw := num(r["heading"])) is None:
            continue
        rows.append(
            {
                "id": r["id"],
                "kind": "kartaview",
                "source": "metadata_gps_heading",
                "heading_deg": yaw,
                "xy": np.array(
                    grid.project(float(r["lng"]), float(r["lat"])), float
                ).tolist(),
                "target_features": [],
                "sequence": r["sequenceId"],
                "gps_accuracy_m": num(r["gpsAccuracy"]),
                "fov_as_reported": r["fieldOfView"],
            }
        )
    counts["kartaview_construction_views_pre2019"] = sum(
        r["kind"] == "kartaview" for r in rows
    )
    return rows, counts


def plausible_pairs(indices, cameras, dirs, ds):
    if len(indices) < 2:
        return []
    pairs = []
    for i, j in combinations(indices, 2):
        a, b = cameras[i], cameras[j]
        if a.get("sha1") and a["sha1"] == b.get("sha1"):
            continue
        delta = float(np.linalg.norm(np.array(a["xy"]) - b["xy"]))
        if delta < 4:
            continue
        cos = float(np.clip(dirs[i] @ dirs[j], -1, 1))
        if not np.cos(np.deg2rad(65)) <= cos <= np.cos(np.deg2rad(7)):
            continue
        angle = float(np.rad2deg(np.arccos(cos)))
        pairs.append((abs(angle - 22), ds[i] + ds[j], i, j, delta, angle))
    return sorted(pairs)[:6]


def run():
    grid = Grid()
    b, _, _ = load_map(grid, Path(".cache/osm"))
    geoms = [r[1] for r in b]
    tree = shapely.STRtree(geoms)
    primary = json.loads((WALL / "primary_lidar-planes.json").read_bytes())["results"]
    edges = json.loads((WOUT / "edges.json").read_bytes())["features"]
    cams, counts = image_sources(grid)
    xy = np.array([r["xy"] for r in cams])
    yaw = np.deg2rad(
        [np.nan if r["heading_deg"] is None else r["heading_deg"] for r in cams]
    )
    view = np.column_stack([np.sin(yaw), -np.cos(yaw)])
    all_rows = []
    best = None
    for key, plane in primary.items():
        e = edges[key]
        if e["family"] != "ordinary" or plane["status"] != "measured":
            continue
        lo, hi = plane["along_support_m"]
        start = np.array(e["start"])
        axis = np.array(e["axis"])
        n = np.array(e["outward"])
        links = np.array(
            [bool(set(e["members"]).intersection(c["target_features"])) for c in cams]
        )
        for frac in (0.25, 0.5, 0.75):
            st = lo + frac * (hi - lo)
            target = (
                start
                + st * axis
                + (plane["offset_m"] + plane["slope"] * (st - plane["mid_m"])) * n
            )
            ray = target - xy
            dist = np.linalg.norm(ray, axis=1)
            direction = ray / np.maximum(0.001, dist[:, None])
            angular = np.sum(view * direction, axis=1)
            ok = (
                (dist >= 6)
                & (dist <= 90)
                & ((-direction) @ n >= 0.34)
                & ((angular >= np.cos(np.deg2rad(35))) | (np.isnan(angular) & links))
            )
            allowed = []
            for i in np.flatnonzero(ok):
                # A calibrated mapper could later support farther/occluded views; the primary test ignores them.
                li = LineString(
                    [xy[i] + direction[i] * 0.2, target - direction[i] * 2.5]
                )
                touching = tree.query(li, predicate="intersects")
                if any(li.intersection(geoms[j]).length > 0.75 for j in touching):
                    continue
                allowed.append(int(i))
            cc = [i for i in allowed if cams[i]["kind"] == "commons" and links[i]]
            kk = [i for i in allowed if cams[i]["kind"] == "kartaview"]
            pc = plausible_pairs(cc, cams, direction, dist)
            pk = plausible_pairs(kk, cams, direction, dist)
            cids = [cams[i]["id"] for i in cc]
            ks = [cams[i]["id"] for i in kk]
            row = {
                "wall": key,
                "parent": e["parent"],
                "fraction": frac,
                "station_m": float(st),
                "target_xy": target.tolist(),
                "direct_commons_ids": cids,
                "eligible_all_commons_ids": [
                    cams[i]["id"] for i in allowed if cams[i]["kind"] == "commons"
                ],
                "kartaview_ids": ks,
                "qualified_commons_pairs": len(pc),
                "qualified_karta_pairs": len(pk),
            }
            all_rows.append(row)
            if not pc and not pk:
                continue
            pairs = pc or pk
            ray_ids = cc if pc else kk
            val = (
                int(bool(pc)),
                min(len(ray_ids), 4),
                min(len(pairs), 6),
                plane["support_cells"],
            )
            tie = (key, frac)
            if best is not None and (
                val < best[0] or (val == best[0] and tie >= best[1])
            ):
                continue
            used = []
            for _, _, i, j, _, _ in pairs:
                for h in (i, j):
                    if h not in used:
                        used.append(h)
            for h in ray_ids:
                if h not in used:
                    used.append(h)
            best = (
                val,
                tie,
                {
                    **row,
                    "primary_support_cells": plane["support_cells"],
                    "rank": list(val),
                    "selected_cameras": [
                        {**cams[i], "range_to_target_m": float(dist[i])}
                        for i in used[:4]
                    ],
                    "best_pair_baseline_m": pairs[0][4],
                    "best_pair_angle_deg": pairs[0][5],
                },
            )
    out = {
        "source_inventory": counts,
        "source_role": "Only primary 2021 and photo/map inputs, independent 2018 withheld. Each entry tests the very same station for its cameras. No supplied yaw implies a direct subject-link requirement. KartaView nominal headings and reported GPS are loose priors, not metric camera poses.",
        "selected": best[2] if best else None,
        "all_stations": all_rows,
    }
    (HERE / "source-shortlist.json").write_text(
        json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n"
    )
    print(
        counts,
        "selected",
        out["selected"]
        and (
            out["selected"]["wall"],
            [i["id"] for i in out["selected"]["selected_cameras"]],
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
