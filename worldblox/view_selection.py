"""Shortlist street frames for wall patches using map geometry before reading any pixels."""

import argparse
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from .export import write_json
from .grid import Grid
from .mapdata import load_map


@dataclass
class Frame:
    id: str
    sequence: str
    point: np.ndarray
    heading: float
    direction_source: str
    accuracy: float | None


def frame_directions(grid, rows):
    groups = defaultdict(list)
    for row in rows:
        if row["projection"] == "PLANE":
            groups[row["sequenceId"]].append(row)
    frames = []
    for sequence, records in sorted(groups.items()):
        records.sort(key=lambda p: int(p["sequenceIndex"]))
        points = np.array(
            [grid.project(float(r["lng"]), float(r["lat"])) for r in records]
        )
        # Some suppliers encode every heading as zero. Recover a direction hint only on
        # a locally connected moving trajectory; keep it separate from a reported bearing.
        headings = [
            float(r["heading"]) if r["heading"] is not None else np.nan for r in records
        ]
        informative = len({np.round(h, 1) for h in headings if np.isfinite(h)}) > 1
        for i, (r, xy, heading) in enumerate(zip(records, points, headings)):
            basis = "reported_heading"
            if (
                not np.isfinite(heading)
                or not 0 <= heading < 360
                or (not informative and heading == 0)
            ):
                near = [
                    j
                    for j in range(max(0, i - 2), min(len(records), i + 3))
                    if abs(int(records[j]["sequenceIndex"]) - int(r["sequenceIndex"]))
                    <= 2
                ]
                delta = points[near[-1]] - points[near[0]]
                if not 4 <= np.linalg.norm(delta) <= 60:
                    continue
                heading = np.degrees(np.arctan2(delta[0], -delta[1])) % 360
                basis = "inferred_travel_direction"
            acc = float(r["gpsAccuracy"]) if r.get("gpsAccuracy") is not None else None
            if acc is not None and (acc > 25 or acc < 0 or not np.isfinite(acc)):
                continue
            frames.append(Frame(str(r["id"]), str(sequence), xy, heading, basis, acc))
    return frames


def wall_targets(features, grid):
    for fid, shape, _ in features:
        for n, poly in enumerate(shapely.get_parts(shape)):
            if poly.geom_type != "Polygon":
                continue
            ring = np.array(orient(poly, sign=1).exterior.coords)
            for k, (a, d) in enumerate(zip(ring[:-1], np.diff(ring, axis=0))):
                length = np.linalg.norm(d)
                if length < 4:
                    continue
                pieces = int(np.ceil(length / 18))
                for ix in range(pieces):
                    p = a + d * ((ix + 0.5) / pieces)
                    if grid.polygon.covers(Point(p)):
                        yield (
                            f"{fid}/{n}/{k}/{ix}",
                            fid,
                            p,
                            np.array([d[1], -d[0]]) / length,
                        )


def sightlines(frames, features, grid):
    if not frames:
        return {}, {patch: fid for patch, fid, _, _ in wall_targets(features, grid)}
    footprint_tree = shapely.STRtree([f[1] for f in features])
    positions = cKDTree([f.point for f in frames])
    hits, patch_ids = defaultdict(dict), {}
    for patch, fid, p, normal in wall_targets(features, grid):
        patch_ids[patch] = fid
        for j in positions.query_ball_point(p, 60):
            frame = frames[j]
            delta = frame.point - p
            distance = np.linalg.norm(delta)
            if distance < 6 or (delta @ normal) / distance < 0.50:
                continue
            bearing = np.degrees(np.arctan2(-delta[0], delta[1])) % 360
            offset = abs((bearing - frame.heading + 180) % 360 - 180)
            if offset > 32:
                continue
            sight = LineString([frame.point, p + 0.05 * delta / distance])
            if len(footprint_tree.query(sight, predicate="intersects")):
                continue
            hits[frame.id][patch] = float(bearing)
    return dict(hits), patch_ids


def pick_frames(hits, budget):
    if budget < 1:
        raise ValueError("Provide a positive frame budget")
    # Greedily cover an unseen patch, then reward a second suitably separated look.
    # Bearings subtend the angle at the wall target. Distinct IDs alone may be near-duplicates.
    observed = defaultdict(list)
    chosen = []
    remaining = sorted(k for k, v in hits.items() if v)
    for _ in range(min(budget, len(remaining))):
        best = None
        for frame in remaining:
            gain = []
            for patch, bearing in hits[frame].items():
                before = observed.get(patch, [])
                if not before or (
                    len(before) == 1
                    and 10 <= abs((bearing - before[0] + 180) % 360 - 180) <= 65
                ):
                    gain.append((patch, bearing, 2 if not before else 1))
            score = sum(w for _, _, w in gain)
            if score and (best is None or score > best[0]):
                best = (score, frame, gain)
        if best is None:
            break
        _, frame, gain = best
        for patch, bearing, _ in gain:
            observed[patch].append(bearing)
        remaining.remove(frame)
        chosen.append(
            {
                "frame": frame,
                "new_or_second_patches": len(gain),
                "cumulative_patches": len(observed),
                "cumulative_two_angles": sum(len(x) == 2 for x in observed.values()),
            }
        )
    return chosen, observed


def select_views(build, catalog, cache, budget):
    raw = catalog.read_bytes()
    catalog_data = json.loads(
        gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
    )
    manifest = json.loads((build / "manifest.json").read_bytes())
    if catalog_data["bounds_wsen"] != manifest["bounds_wsen"]:
        raise ValueError("Camera catalog belongs to another region")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    rows = [
        dict(zip(catalog_data["columns"], row, strict=True))
        for row in catalog_data["rows"]
    ]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate photo ID in catalog")
    features, _, source = load_map(grid, cache / "osm")
    if (
        source["responses_sha256"]
        != json.loads((build / "sources.json").read_bytes())["map"]["responses_sha256"]
    ):
        raise ValueError("Footprint snapshot differs from the generated region")
    ids = {r["id"] for r in manifest["features"]}
    features = [f for f in features if f[0] in ids]
    frames = frame_directions(grid, rows)
    by_id = {f.id: f for f in frames}
    hits, owners = sightlines(frames, features, grid)
    selected, coverage = pick_frames(hits, budget)
    for row in selected:
        f = by_id[row["frame"]]
        row.update(
            sequence=f.sequence,
            direction_source=f.direction_source,
            gps_accuracy_m=f.accuracy,
            wall_candidates=sorted(hits[f.id]),
            feature_ids=sorted({owners[p] for p in hits[f.id]}),
        )
    return {
        "bounds_wsen": manifest["bounds_wsen"],
        "photo_metadata_sha256": sha256(raw).hexdigest(),
        "osm_response_hashes": source["responses_sha256"],
        "input_frames": len(rows),
        "with_usable_heading_hint": len(frames),
        "reported_heading": sum(
            f.direction_source == "reported_heading" for f in frames
        ),
        "screened_wall_patches": len(owners),
        "frames_with_candidate_sightlines": len(hits),
        "frame_budget": budget,
        "selected_frames": len(selected),
        "candidate_patches": len(coverage),
        "candidate_features": len({owners[p] for p in coverage}),
        "patches_with_second_angle": sum(len(b) == 2 for b in coverage.values()),
        "selected": selected,
        "scope": "Metadata shortlist. Assumed 32 degree half-angle, 6–60 m range, outward-facing wall and unobstructed plan ray. GPS, actual lens, vehicle yaw, foliage and dates need pixel registration. No selected wall is graded by this step. Split capture sessions before constructing or validating geometry.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("camera_catalog", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    cli.add_argument("--budget", type=int, default=96)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    report = select_views(args.build, args.camera_catalog, args.cache, args.budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("selected", "osm_response_hashes")
            }
        )
    )
