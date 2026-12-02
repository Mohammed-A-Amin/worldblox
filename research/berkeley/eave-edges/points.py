"""Select ordinary building edges from the pinned map and gather two separate raw lidar profiles."""

import argparse
import hashlib
import io
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import laspy
import numpy as np
import shapely
from shapely.geometry import Polygon

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import GEODETIC_RADIUS, _fingerprint, _mercator

HERE = Path(__file__).resolve().parent
BUILDS = {
    "berkeley": "build/constrained-ground-fit/native",
    "oakland": "build/circulation-refinement/oakland-rigid-transfer/original",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(region, cache):
    build = Path(BUILDS[region])
    meta = json.loads((build / "manifest.json").read_bytes())
    src = json.loads((build / "sources.json").read_bytes())
    grid = Grid(meta["bounds_wsen"], meta["tile_size_m"])
    buildings, _, osm = load_map(grid, cache / "osm")
    if osm["responses_sha256"] != src["map"]["responses_sha256"]:
        raise ValueError("Changed source map")
    ids = {r["id"]: r for r in meta["features"]}
    parents = osm["building_parent_ids"]
    membership = Counter(parents.get(i, i) for i in ids)
    shapes = [r[1] for r in buildings]
    tree = shapely.STRtree(shapes)
    rows = {}
    counts = Counter()
    for i, (ident, poly, tags) in enumerate(buildings):
        if ident not in ids:
            continue
        if (
            ids[ident]["clipped_at_selection"]
            or poly.geom_type != "Polygon"
            or tags.get("building") == "roof"
            or ident in {"w24024509", "w24025040"}
            or membership[parents.get(ident, ident)] != 1
        ):
            counts["ineligible_parent"] += 1
            continue
        counts["eligible_ordinary_parent"] += 1
        ring = np.asarray(shapely.orient_polygons(poly).exterior.coords)
        options = []
        for edge, (u, v) in enumerate(pairwise(ring)):
            delta = v - u
            length = np.linalg.norm(delta)
            if length < 16:
                continue
            counts["long_segments"] += 1
            axis = delta / length
            n = np.array([axis[1], -axis[0]])
            a = u + axis * 2
            b = v - axis * 2
            outer = Polygon([a - n * 0.01, b - n * 0.01, b + n * 3, a + n * 3])
            inner = Polygon([a - n * 3, b - n * 3, b - n * 0.02, a - n * 0.02])
            band = Polygon([a - n * 3, b - n * 3, b + n * 3, a + n * 3])
            if (
                inner.intersection(poly).area < 0.999 * inner.area
                or outer.intersection(poly).area > length * 0.03
                or any(j != i for j in tree.query(band, predicate="intersects"))
            ):
                counts["rejected_plan_or_neighbor"] += 1
                continue
            options.append((length, edge, u, axis, n, band))
        if options:
            counts["selected_parents"] += 1
        counts["eligible_beyond_two_per_parent"] += max(len(options) - 2, 0)
        for length, edge, u, axis, n, band in sorted(
            options, key=lambda x: (-x[0], x[1])
        )[:2]:
            key = f"{ident}-{edge}"
            zone = (
                "transfer"
                if region == "oakland"
                else "west"
                if poly.bounds[2] < 0.45 * grid.width
                else "east"
                if poly.bounds[0] >= 0.55 * grid.width
                else "buffer"
            )
            rows[key] = {
                "id": key,
                "parent": parents.get(ident, ident),
                "feature": ident,
                "edge_index": edge,
                "start": u.tolist(),
                "axis": axis.tolist(),
                "outward": n.tolist(),
                "length_m": float(length),
                "zone": zone,
                "bounds": list(band.bounds),
            }
    return grid, rows, dict(counts), src


def extract(region, cache, out, selection=None, *, construction_only=False):
    grid, edges, counts, src = select(region, cache) if selection is None else selection
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(edges)
    bounds = np.array([edges[k]["bounds"] for k in ids]).reshape(-1,4)
    lon0, lat0 = grid.lonlat(bounds[:, 0], bounds[:, 3])
    lon1, lat1 = grid.lonlat(bounds[:, 2], bounds[:, 1])
    x0, y0 = _mercator(lon0, lat0)
    x1, y1 = _mercator(lon1, lat1)
    index = shapely.STRtree(shapely.box(x0, y0, x1, y1))
    receipt = {
        "region": region,
        "bounds_wsen": grid.bounds,
        "selection": counts,
        "features": edges,
        "map": src["map"]["responses_sha256"],
        "flights": {},
    }
    labels = ("primary_lidar",) if construction_only else ("primary_lidar", "evaluation_only_lidar")
    for label in labels:
        tick = perf_counter()
        dataset = src["survey"][label]["dataset"]
        root = cache / "worldblox/survey"
        raw = root / "raw" / dataset
        stats = json.loads(
            (
                root / "derived" / _fingerprint(grid) / dataset / "source.json"
            ).read_bytes()
        )
        fingerprint = hashlib.sha256(
            json.dumps(stats["raw_sha256"], sort_keys=True).encode()
        ).hexdigest()
        if fingerprint != src["survey"][label]["snapshot_manifest_sha256"]:
            raise ValueError("Different survey source")
        cube = json.loads((raw / "ept.json").read_bytes())["bounds"]
        collected = {k: [] for k in ids}
        nodes = 0
        for rel, sha in sorted(stats["raw_sha256"].items()):
            if not rel.endswith(".laz"):
                continue
            depth, col, row, _ = map(int, Path(rel).stem.split("-"))
            step = (cube[3] - cube[0]) / (2**depth)
            mx = cube[0] + col * step
            my = cube[1] + row * step
            near = index.query(shapely.box(mx, my, mx + step, my + step))
            if not len(near):
                continue
            data = (raw / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Changed node {rel}")
            cloud = laspy.read(io.BytesIO(data), laz_backend=laspy.LazBackend.Lazrs)
            nodes += 1
            cls = np.asarray(cloud.classification)
            first = np.asarray(cloud.return_number) == 1
            total = np.asarray(cloud.number_of_returns)
            keep = (
                ~np.asarray(cloud.withheld, dtype=bool)
                & np.isin(cls, [1, 2, 6])
                & (first | (cls == 2))
            )
            if not keep.any():
                continue
            x, z = grid.project(
                np.degrees(np.asarray(cloud.x)[keep] / GEODETIC_RADIUS),
                np.degrees(
                    np.arctan(np.sinh(np.asarray(cloud.y)[keep] / GEODETIC_RADIUS))
                ),
            )
            h = np.asarray(cloud.z)[keep]
            c = cls[keep]
            ret = first[keep]
            nr = total[keep]
            for j in near:
                key = ids[j]
                v = edges[key]
                xmin, zmin, xmax, zmax = bounds[j]
                inside = (x >= xmin) & (x <= xmax) & (z >= zmin) & (z <= zmax)
                if not inside.any():
                    continue
                delta = np.column_stack(
                    [x[inside] - v["start"][0], z[inside] - v["start"][1]]
                )
                along = delta @ v["axis"]
                across = delta @ v["outward"]
                good = (along >= 2) & (along <= v["length_m"] - 2) & (abs(across) <= 3)
                if good.any():
                    collected[key].append(
                        np.column_stack(
                            [
                                along[good],
                                across[good],
                                h[inside][good],
                                c[inside][good],
                                ret[inside][good],
                                nr[inside][good],
                            ]
                        ).astype(np.float32)
                    )
        arrays = {
            k: np.vstack(v) if v else np.empty((0, 6), dtype=np.float32)
            for k, v in collected.items()
        }
        p = out / (label + ".npz")
        np.savez_compressed(p, **arrays)
        receipt["flights"][label] = {
            "dataset": dataset,
            "snapshot_manifest_sha256": fingerprint,
            "raw_nodes_read": nodes,
            "edge_point_assignments": sum(map(len, arrays.values())),
            "cropped_sha256": digest(p),
            "seconds": perf_counter() - tick,
        }
        print(
            region,
            label,
            len(ids),
            nodes,
            receipt["flights"][label]["edge_point_assignments"],
            flush=True,
        )
    write_json(out / "edges.json", receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", choices=BUILDS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    extract(a.region, a.cache, a.output)
