"""Dissolve mapped building parts, count ordinary exterior runs, and reuse G01 raw flight crops."""

import json
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE = Path(__file__).resolve().parent
OUT = Path("build/wall-observability")
G01 = HERE.parent / "eave-edges"
sys.path.append(str(G01))
from points import extract, BUILDS

LANDMARKS = {"w24024509", "w24025040"}


def geoms(shape, kind):
    if shape.is_empty:
        return []
    if shape.geom_type == kind:
        return [shape]
    return [s for x in getattr(shape, "geoms", []) for s in geoms(x, kind)]


def select(root=None, cache=Path(".cache")):
    root = root or Path(BUILDS["berkeley"])
    src = json.loads((root / "sources.json").read_bytes())
    meta = json.loads((root / "manifest.json").read_bytes())
    grid = Grid(meta["bounds_wsen"], meta["tile_size_m"])
    buildings, _, osm = load_map(grid, cache/"osm")
    if osm["responses_sha256"] != src["map"]["responses_sha256"]:
        raise ValueError("Changed OSM input")
    emitted = {f["id"] for f in meta["features"]}
    pids = osm["building_parent_ids"]
    grouped = defaultdict(list)
    schema = Counter()
    lengths = Counter()
    parent_stats = defaultdict(Counter)
    for ident, poly, t in buildings:
        if ident in emitted:
            grouped[pids.get(ident, ident)].append((ident, poly, t))
    families = {
        k: (
            "landmark"
            if (k in LANDMARKS or any(i in LANDMARKS for i, _, _ in vals))
            else "roof_shelter"
            if all(t.get("building") == "roof" for _, _, t in vals)
            else "ordinary"
        )
        for k, vals in grouped.items()
    }
    names = sorted(grouped)
    polys = [
        shapely.orient_polygons(
            unary_union([p for _, p, _ in grouped[k]]).simplify(
                0.15, preserve_topology=True
            )
        )
        for k in names
    ]
    index = shapely.STRtree(polys)
    features = {}
    for i, (parent, poly) in enumerate(zip(names, polys, strict=True)):
        family = families[parent]
        schema[family + "_parents"] += 1
        schema["multipart_map_parents"] += int(len(grouped[parent]) > 1)
        schema["resolved_map_features"] += len(grouped[parent])
        if family == "roof_shelter":
            continue
        other = [
            int(j)
            for j in index.query(poly.buffer(3.1), predicate="intersects")
            if i != j
        ]
        adjacent = unary_union([polys[j].buffer(0.05) for j in other])
        seq = 0

        def count(key, length):
            schema[family + "_" + key] += 1
            lengths[family + "_" + key] += length
            parent_stats[parent][key] += 1

        for pc in geoms(poly, "Polygon"):
            for ring_name, ring in [
                ("exterior", pc.exterior),
                *[("courtyard", r) for r in pc.interiors],
            ]:
                for u, v in pairwise(np.asarray(ring.coords)):
                    ls = LineString([u, v])
                    inside = ls.intersection(grid.polygon)
                    if inside.is_empty:
                        continue
                    parts = geoms(inside, "LineString")
                    for within in parts:
                        if within.length < 0.05:
                            continue
                        count("in_grid_before_neighbor_dedup", within.length)
                        visible = within.difference(adjacent)
                        lengths[family + "_removed_shared_m"] += (
                            within.length - visible.length
                        )
                        for seg in geoms(visible, "LineString"):
                            if seg.length < 0.05:
                                continue
                            count("all_exposed_runs", seg.length)
                            seq += 1
                            if seg.length < 12:
                                count("short_run", seg.length)
                                continue
                            start, finish = np.array(seg.coords)[[0, -1]]
                            if (finish - start) @ (v - u) < 0:
                                start, finish = finish, start
                            direction = finish - start
                            length = np.linalg.norm(direction)
                            axis = direction / length
                            n = np.array([axis[1], -axis[0]])
                            a = start + axis * 2
                            b = finish - axis * 2
                            inner = Polygon(
                                [a - n * 3, b - n * 3, b - n * 0.02, a - n * 0.02]
                            )
                            outer = Polygon(
                                [a + n * 0.02, b + n * 0.02, b + n * 3, a + n * 3]
                            )
                            band = Polygon([a - n * 3, b - n * 3, b + n * 3, a + n * 3])
                            if (
                                inner.intersection(poly).area < 0.995 * inner.area
                                or outer.intersection(poly).area > length * 0.03
                            ):
                                count("near_corner_or_narrow", length)
                                continue
                            if any(polys[j].intersects(band) for j in other):
                                count("near_other_envelope", length)
                                continue
                            count("selected", length)
                            key = f"{parent}-e{seq:04d}"
                            features[key] = {
                                "id": key,
                                "feature": parent,
                                "parent": parent,
                                "family": family,
                                "ring": ring_name,
                                "start": start.tolist(),
                                "axis": axis.tolist(),
                                "outward": n.tolist(),
                                "length_m": float(length),
                                "bounds": list(band.bounds),
                                "members": [k for k, _, _ in grouped[parent]],
                            }
    counts = {
        "counts": dict(schema),
        "lengths_m": dict(lengths),
        "parent_counts": dict(parent_stats),
        "map_parents": len(grouped),
        "emitted_features": len(emitted),
        "parameters": "All surviving ordinary and separately tagged landmark runs, including courtyards.",
    }
    return grid, features, counts, src


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('.cache'))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--construction-only',action='store_true')
    args=parser.parse_args()
    selection=select(args.package,args.cache)
    if args.package is None:
        (HERE/"inventory.json").write_text(json.dumps(selection[2],sort_keys=True,indent=1)+"\n")
    print(selection[2]["counts"],flush=True)
    extract(args.package.name if args.package else "berkeley",args.cache,args.output,selection=selection,construction_only=args.construction_only)
