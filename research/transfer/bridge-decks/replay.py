"""Recompile a mapped straight bridge using classified deck returns and the normal tile pipeline."""

import json, sys
from hashlib import file_digest
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon
from worldblox.grid import Grid
from worldblox.mapdata import load_map, POINT_PROPS
from worldblox.build import compile_region, load_policy
from worldblox.survey import prepare_survey


def fit(frame, cloud):
    half = frame["length_m"] / 2
    use = (abs(cloud[:, 0]) <= half) & (abs(cloud[:, 1]) < 20)
    a = cloud[use]
    if len(a) < 100:
        raise ValueError("Insufficient classified deck coverage")
    cells = np.floor(a[:, :2] * 2).astype(int)
    _, groups = np.unique(cells, axis=0, return_inverse=True)
    ordered = np.argsort(groups)
    q = np.array(
        [
            np.median(a[ids], axis=0)
            for ids in np.split(ordered, np.where(np.diff(groups[ordered]))[0] + 1)
        ]
    )
    if len(q) < 100:
        raise ValueError("Insufficient classified deck coverage")
    x = np.c_[q[:, :2], np.ones(len(q))]
    p = np.linalg.lstsq(x, q[:, 2], rcond=None)[0]
    for _ in range(3):
        mask = abs(x @ p - q[:, 2]) < 0.18
        if mask.mean() < 0.8:
            raise ValueError("No single coherent bridge deck")
        p = np.linalg.lstsq(x[mask], q[mask, 2], rcond=None)[0]
    # Count occupied metric cells equally. A fringe of sparse returns should not widen a bridge.
    q = q[mask]
    rows = []
    for st in np.arange(-half + 1, half, 1):
        strip = q[abs(q[:, 0] - st) < 0.65, 1]
        if len(strip) >= 12 and min(strip) < -1 and max(strip) > 1:
            rows.append([st, *np.quantile(strip, [0.02, 0.98])])
    if len(rows) < 0.60 * frame["length_m"]:
        raise ValueError("Too few supported cross-sections")
    # Robust common width avoids following the survey classification boundary into the bank.
    widths = np.asarray(rows)
    lo, hi = np.median(widths[:, 1:], axis=0)
    if (
        max(np.abs(np.quantile(widths[:, 1:], [0.25, 0.75], axis=0) - [lo, hi]).ravel())
        > 1.6
    ):
        raise ValueError("Deck width is not stable")
    axis, cross, center = map(
        np.array, (frame["axis"], frame["across"], frame["center"])
    )
    xy = np.array(
        [
            center + axis * t + cross * w
            for t, w in [(-half, lo), (half, lo), (half, hi), (-half, hi)]
        ]
    )
    plane = axis * p[0] + cross * p[1]
    return (
        Polygon(xy),
        [*plane, p[2] - center @ plane],
        dict(
            classified_returns=len(a),
            fit_cells=len(q),
            cross_sections=len(rows),
            lateral_limits_m=[lo, hi],
            width_m=hi - lo,
        ),
    )


def apply_decks(s, regions, joins, rails=False, *, trace_rails=None):
    fitted = {}
    records = {}
    for regional in regions:
        fr = json.loads((regional / "frame.json").read_bytes())
        (f,) = [f for f in s.features if f.id == fr["feature"] and f.kind == "bridge"]
        ends = np.array([f.centerline.coords[0], f.centerline.coords[-1]])
        if not (
            np.allclose(ends.mean(axis=0), fr["center"])
            and np.allclose(ends[1] - ends[0], np.array(fr["axis"]) * fr["length_m"])
        ):
            raise ValueError("The survey frame differs from the mapped bridge")
        path = regional / "primary-bridge.npy"
        f.geometry, f.deck_plane, record = fit(fr, np.load(path))
        with path.open("rb") as fp:
            record["crop_sha256"] = file_digest(fp, "sha256").hexdigest()
        fitted[f.id] = f
        records[f.id] = dict(record, plane=f.deck_plane, surface_owner=f.id)
    for sidewalk in fitted.values():
        if sidewalk.tags.get("footway") != "sidewalk":
            continue
        matches = []
        for road in fitted.values():
            if "separate" not in (
                road.tags.get("sidewalk"),
                road.tags.get("sidewalk:left"),
                road.tags.get("sidewalk:right"),
            ):
                continue
            if sidewalk.material != road.material or sidewalk.tags.get(
                "layer", "0"
            ) != road.tags.get("layer", "0"):
                continue
            shared = road.geometry.intersection(sidewalk.geometry)
            if shared.area < 0.90 * min(road.geometry.area, sidewalk.geometry.area):
                continue
            sample = np.c_[
                np.asarray(shared.convex_hull.exterior.coords),
                np.ones(len(shared.convex_hull.exterior.coords)),
            ]
            if (
                max(abs(sample @ (np.array(road.deck_plane) - sidewalk.deck_plane)))
                < 0.12
            ):
                matches.append(road)
        if len(matches) == 1:
            road = matches[0]
            road.geometry = road.geometry.union(sidewalk.geometry)
            sidewalk.deck_plane = road.deck_plane
            records[sidewalk.id].update(surface_owner=road.id, plane=road.deck_plane)
    if rails:
        if trace_rails is None:
            from rails import trace as trace_rails

        for regional in regions:
            fr = json.loads((regional / "frame.json").read_bytes())
            f = fitted[fr["feature"]]
            if records[f.id]["surface_owner"] == f.id:
                f.deck_rails = trace_rails(
                    f, fr, records[f.id], np.load(regional / "primary-surface.npy")
                )
                records[f.id]["surveyed_edge_runs"] = f.deck_rails
    for f in fitted.values():
        record = records[f.id]
        approaches = set()
        if joins:
            for end in np.array([f.centerline.coords[0], f.centerline.coords[-1]]):
                for way in s.features:
                    if (
                        way.kind != "road"
                        or way.centerline is None
                        or way.centerline.length < 1
                    ):
                        continue
                    ends = np.array(
                        [way.centerline.coords[0], way.centerline.coords[-1]]
                    )
                    if min(np.linalg.norm(ends - end, axis=1)) < 0.001:
                        approaches.add(way.id)
                        entries = s.bridge_approaches.setdefault(way.id, [])
                        if not any(
                            np.linalg.norm(pt - end) < 0.001 for pt, _ in entries
                        ):
                            entries.append((end, np.array(f.deck_plane)))
        record["approach_ways"] = sorted(approaches)
    # All mapped lines have contributed their approaches. Emit each physical deck once.
    s.features = [
        f
        for f in s.features
        if f.id not in records or records[f.id]["surface_owner"] == f.id
    ]
    return records


def replay(
    base,
    regional,
    out,
    joins=False,
    extra=(),
    rails=False,
    roof_guides=None,
    select_planar_roofs=False,
    roof_observations=None,
):
    prior = json.loads((base / "sources.json").read_bytes())
    grid = Grid(json.loads((base / "manifest.json").read_bytes())["bounds_wsen"])
    b, s, src = load_map(grid, Path(".cache/osm"), path_entries=True)
    assert src["responses_sha256"] == prior["map"]["responses_sha256"]
    src["survey_bridge_trial"] = apply_decks(s, [regional, *extra], joins, rails)
    s.index = shapely.STRtree(
        [
            v.geometry.buffer(8) if v.kind in POINT_PROPS else v.geometry
            for v in s.features
        ]
    )
    if out.exists():
        raise ValueError("Use a fresh output directory")
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="auto")
    compile_region(
        grid,
        survey,
        b,
        s,
        src,
        out,
        load_policy(None),
        registered_facades=True,
        fit_walking_decks=True,
        wall_observations=Path("build/wall-observability"),
        roof_guides=roof_guides,
        select_planar_roofs=select_planar_roofs,
        roof_observations=roof_observations,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "regional", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("extra", nargs="*", type=Path)
    parser.add_argument("--joins", action="store_true")
    parser.add_argument("--rails", action="store_true")
    parser.add_argument("--roof-guides", type=Path)
    parser.add_argument("--roof-observations", type=Path)
    parser.add_argument("--select-planar-roofs", action="store_true")
    replay(**vars(parser.parse_intermixed_args()))
