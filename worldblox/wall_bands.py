"""Reconstruct projecting horizontal wall bands from wall-aligned survey returns."""

from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import trimesh
from shapely.geometry import Point


def fit_bands(points, length, floor, roof):
    if len(points) < 60 or roof - floor < 4:
        return []
    station, depth, z, cls, first, last = points.T
    use = (abs(depth) < 1.5) & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1)))
    station, depth, z = station[use], depth[use], z[use]
    bins = np.arange(floor + 2.4, roof - 0.45, 0.12)
    if len(bins) < 4:
        return []
    counts = np.histogram(z, bins)[0]
    peaks = find_peaks(counts, prominence=max(8, length * 0.24), distance=5)[0]
    runs = []
    for peak in peaks:
        level = (bins[peak] + bins[peak + 1]) / 2
        near = abs(z - level) < 0.13
        if near.sum() < 12:
            continue
        level = float(np.median(z[near]))
        rows = []
        for k in range(int(length // 1.5)):
            local = (station >= k * 1.5) & (station < (k + 1) * 1.5)
            cap = local & (abs(z - level) < 0.14)
            flank = local & (abs(z - level) > 0.28) & (abs(z - level) < 1.15)
            if cap.sum() < 3 or flank.sum() < 2:
                continue
            lip = float(np.quantile(depth[cap], 0.75))
            back = float(np.median(depth[flank]))
            if 0.14 < lip < 1.35 and lip - back > 0.17 and abs(back) < 0.40:
                rows.append((k, lip, float(np.median(z[cap]))))
        if not rows:
            continue
        rows = np.array(rows)
        cuts = (np.diff(rows[:, 0]) != 1) | (abs(np.diff(rows[:, 1])) > 0.24)
        for group in np.split(rows, np.flatnonzero(cuts) + 1):
            if len(group) < 3:
                continue
            left = float(group[0, 0] * 1.5)
            right = float((group[-1, 0] + 1) * 1.5)
            front = float(np.median(group[:, 1]))
            feature = (
                (station >= left)
                & (station < right)
                & (abs(z - level) < 0.30)
                & (abs(depth - front) < 0.23)
            )
            if feature.sum() < 8:
                continue
            bottom, top = np.quantile(z[feature], [0.08, 0.92])
            if top - bottom < 0.055:
                continue
            # Validate the cross section against all local observations at its
            # elevation. Each occupied longitudinal station gets one vote.
            in_band = (z >= bottom) & (z <= top)
            votes = []
            for k, *_ in group:
                use = in_band & (station >= k * 1.5) & (station < (k + 1) * 1.5)
                if use.sum() >= 2:
                    votes.append(np.median(abs(depth[use]) - abs(depth[use] - front)))
            if len(votes) < 3 or np.median(votes) < 0.06:
                continue
            runs.append(
                dict(
                    start=left,
                    end=right,
                    outward_m=front,
                    top_m=float(top),
                    bottom_m=float(bottom),
                    stations=len(group),
                )
            )
    return runs


def fit_wall_members(points, length, floor, roof):
    horizontal = fit_bands(points, length, floor, roof)
    for band in horizontal:
        yield dict(orientation="horizontal", **band)
    base = floor + 2.4
    height = roof - 0.45 - base
    if height < 4.5:
        return
    # Search the same measured cross section along height for upright projections.
    upright = points.copy()
    upright[:, 0] = points[:, 2] - base
    upright[:, 2] = points[:, 0]
    for band in fit_bands(upright, height, -2.0, length):
        yield dict(
            orientation="vertical",
            start=band["bottom_m"],
            end=band["top_m"],
            bottom_m=base + band["start"],
            top_m=base + band["end"],
            stations=band["stations"],
            outward_m=band["outward_m"],
        )


class WallBands:
    def __init__(self, directory, map_source, survey, grid):
        directory = Path(directory)
        meta = json.loads((directory / "edges.json").read_bytes())
        if "bounds_wsen" in meta and tuple(meta["bounds_wsen"])!=tuple(grid.bounds):
            raise ValueError("Facade survey must cover the same projected bounds")
        training = meta["flights"]["primary_lidar"]
        self.source_digest=training["cropped_sha256"]
        with (directory/"edges.json").open("rb") as stream:
            self.geometry_digest=file_digest(stream,"sha256").hexdigest()
        if meta["map"] != map_source["responses_sha256"] or training[
            "snapshot_manifest_sha256"
        ] != survey.provenance.get("primary_lidar", {}).get("snapshot_manifest_sha256"):
            raise ValueError(
                "Facade survey and build must use matching map and construction-flight snapshots"
            )
        path = directory / "primary_lidar.npz"
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != training["cropped_sha256"]:
                raise ValueError("Wall survey checksum mismatch")
        self.edges = defaultdict(list)
        for key, edge in meta["features"].items():
            owners = edge.get("members", [edge["feature"]])
            if len(owners) == 1:
                self.edges[owners[0]].append((key, edge))
        self.path = path

    def generate(self, fid, footprint, shell, roof):
        meshes = []
        records = []
        if fid not in self.edges:
            return meshes, records
        with np.load(self.path, allow_pickle=False) as points:
            for key, e in self.edges[fid]:
                a, u, n = map(np.array, (e["start"], e["axis"], e["outward"]))
                center = a + u * (e["length_m"] / 2)
                if footprint.boundary.distance(
                    Point(center)
                ) > 0.08 or footprint.contains(Point(center + n * 0.15)):
                    continue
                for r in fit_wall_members(
                    points[key], e["length_m"], shell.bounds[0, 1], roof
                ):
                    # Only add a member if a horizontal ray sees the expected wall behind it.
                    if r["orientation"] == "horizontal":
                        stations = np.linspace(r["start"] + 0.1, r["end"] - 0.1, 5)
                        heights = np.full(5, (r["top_m"] + r["bottom_m"]) / 2)
                    else:
                        stations = np.full(5, (r["start"] + r["end"]) / 2)
                        heights = np.linspace(r["bottom_m"] + 0.1, r["top_m"] - 0.1, 5)
                    xy = a + stations[:, None] * u + 2 * n
                    eyes = np.column_stack((xy[:, 0], heights, xy[:, 1]))
                    direction = np.tile([-n[0], 0, -n[1]], (5, 1))
                    hits, ids, _ = shell.ray.intersects_location(
                        eyes, direction, multiple_hits=False
                    )
                    if len(ids) != 5 or np.max(abs((hits[:, [0, 2]] - a) @ n)) > 0.12:
                        continue
                    t = np.eye(4)
                    t[[0, 2], 0] = u
                    t[[0, 2], 2] = n
                    position = (
                        a
                        + u * (r["start"] + r["end"]) / 2
                        + n * (r["outward_m"] - 0.13) / 2
                    )
                    t[:3, 3] = [
                        position[0],
                        (r["top_m"] + r["bottom_m"]) / 2,
                        position[1],
                    ]
                    member = trimesh.creation.box(
                        extents=[
                            r["end"] - r["start"],
                            r["top_m"] - r["bottom_m"],
                            r["outward_m"] + 0.13,
                        ],
                        transform=t,
                    )
                    member.visual.face_colors = [164, 159, 148, 255]
                    meshes.append(member)
                    records.append(dict(edge=key, **r))
        return meshes, records
