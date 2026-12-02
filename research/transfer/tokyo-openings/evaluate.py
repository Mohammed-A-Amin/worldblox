"""Withhold real PLATEAU window centers and check whether a shared repetition rule recovers them."""

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from worldblox.export import write_json

BLDG = "{http://www.opengis.net/citygml/building/2.0}"
GML = "{http://www.opengis.net/gml}"
ID = GML + "id"
# PLATEAU 6697 encodes latitude, longitude and Japanese orthometric height.
PROJECT = Transformer.from_crs(6668, 6677, always_xy=True)
MATCH_M = 0.45


@dataclass
class Opening:
    id: str
    wall: str
    center: np.ndarray
    normal: np.ndarray
    width: float
    height: float


def opening(element, wall, project):
    arrays = []
    for coords in element.iter(GML + "posList"):
        points = np.fromstring(coords.text, sep=" ").reshape(-1, 3)
        arrays.append(points)
    if not arrays:
        return None
    lat, lon, z = np.unique(np.concatenate(arrays), axis=0).T
    east, north = project.transform(lon, lat)
    pts = np.column_stack((east, north, z))
    if len(pts) < 3:
        return None
    # Fit a horizontal facade axis and use its bounding center for triangulated panes.
    _, _, basis = np.linalg.svd(
        pts[:, :2] - pts[:, :2].mean(axis=0), full_matrices=False
    )
    axis = basis[0]
    normal = np.array([-axis[1], axis[0]])
    along = pts[:, :2] @ axis
    across = pts[:, :2] @ normal
    center_xy = (
        axis * (along.max() + along.min()) / 2
        + normal * (across.max() + across.min()) / 2
    )
    center = np.r_[center_xy, (z.max() + z.min()) / 2]
    return Opening(element.get(ID), wall, center, normal, np.ptp(along), np.ptp(z))


def read(path, project=PROJECT):
    buildings, counts = {}, Counter()
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == GML + "Envelope" and not element.get("srsName", "").endswith(
            "/6697"
        ):
            raise ValueError(
                "This experiment supports Japanese geographic 3D CRS EPSG:6697"
            )
        if element.tag != BLDG + "Building":
            continue
        counts["buildings"] += 1
        counts["with_lod3"] += int(
            any(e.tag.startswith(BLDG + "lod3") for e in element.iter())
        )
        parents = {
            w: side.get(ID)
            for side in element.iter(BLDG + "WallSurface")
            for w in side.iter(BLDG + "Window")
        }
        windows = []
        for w in element.iter(BLDG + "Window"):
            counts["window_instances"] += 1
            # Unknown wall ownership keeps the observation and prevents cross-facade guesses.
            o = opening(w, parents.get(w) or w.get(ID), project)
            if o is not None:
                windows.append(o)
        counts["door_instances"] += len(list(element.iter(BLDG + "Door")))
        if windows:
            if len({w.id for w in windows}) != len(windows):
                raise ValueError("Duplicate opening ID within a building")
            buildings[element.get(ID)] = windows
        element.clear()
    return buildings, dict(counts)


def split(openings, method):
    if method == "id_dropout":
        return np.array(
            [
                int.from_bytes(hashlib.sha256(o.id.encode()).digest()[:4], "big")
                < 0.30 * 2**32
                for o in openings
            ]
        )
    east = np.array([o.center[0] for o in openings])
    # The mask emulates one contiguous gap. Geometry inside it is withheld from both policies.
    lo, hi = east.min(), east.max()
    return (east >= lo + 0.35 * (hi - lo)) & (east <= lo + 0.65 * (hi - lo))


def wall_groups(visible, *, use_source_walls=True):
    groups = []
    for w in sorted(visible, key=lambda w: w.id):
        for group in groups:
            anchor = group[0]
            if (
                (not use_source_walls or anchor.wall == w.wall)
                and abs(w.normal @ anchor.normal) >= np.cos(np.radians(8))
                and abs((w.center[:2] - anchor.center[:2]) @ anchor.normal) <= 0.4
            ):
                group.append(w)
                break
        else:
            groups.append([w])
    return groups


def proposals(visible):
    loose, supported = [], []
    for group in wall_groups(visible):
        if len(group) < 3:
            continue
        normal = group[0].normal
        axis = np.array([-normal[1], normal[0]])
        rows = []
        for window in sorted(group, key=lambda w: w.center[2]):
            if not rows or window.center[2] - rows[-1][0].center[2] > 0.40:
                rows.append([])
            rows[-1].append(window)
        for row in rows:
            row.sort(key=lambda w: w.center[:2] @ axis)
            along = np.array([w.center[:2] @ axis for w in row])
            gaps = np.diff(along)
            plausible = gaps[(gaps >= 0.55) & (gaps <= 9)]
            if not len(plausible):
                continue
            # Repeated visible inter-window spacing sets the scale. Prefer smaller pitches on ties.
            pitch = min(plausible, key=lambda p: (-sum(abs(plausible - p) <= 0.22), p))
            for idx, gap in enumerate(gaps):
                intervals = round(gap / pitch)
                if not 2 <= intervals <= 5 or abs(gap / intervals - pitch) > 0.22:
                    continue
                left, right = row[idx], row[idx + 1]
                if (
                    abs(left.width - right.width) > 0.4
                    or abs(left.height - right.height) > 0.4
                ):
                    continue
                for n in range(1, intervals):
                    center = left.center + (right.center - left.center) * (
                        n / intervals
                    )
                    candidate = (left.wall, center)
                    loose.append(candidate)
                    if any(
                        abs(float((other.center[:2] - center[:2]) @ axis)) <= 0.35
                        and abs(other.width - left.width) <= 0.4
                        and abs(other.height - left.height) <= 0.4
                        and abs(other.center[2] - center[2]) > 0.65
                        for other in group
                    ):
                        supported.append(candidate)
    return {"same_row": loose, "cross_row": supported}


def score(candidates, targets):
    # Match to separate hidden instances on the same source wall. Nearest first is deterministic.
    if not candidates or not targets:
        return []
    tree = cKDTree([t.center for t in targets])
    pairs = []
    for i, (wall, point) in enumerate(candidates):
        for j in tree.query_ball_point(point, MATCH_M):
            if wall == targets[j].wall:
                pairs.append((np.linalg.norm(point - targets[j].center), i, j))
    used_preds, used_targets, errors = set(), set(), []
    for d, i, j in sorted(pairs):
        if i not in used_preds and j not in used_targets:
            used_preds.add(i)
            used_targets.add(j)
            errors.append(d)
    return errors


def evaluate(buildings):
    out = {}
    for mask in ("id_dropout", "east_strip"):
        rows = []
        for ident, windows in sorted(buildings.items()):
            hidden = split(windows, mask)
            held = [w for w, m in zip(windows, hidden, strict=True) if m]
            seen = [w for w, m in zip(windows, hidden, strict=True) if not m]
            record = {"building": ident, "visible": len(seen), "hidden": len(held)}
            for method, candidates in proposals(seen).items():
                errors = score(candidates, held)
                record[method] = {
                    "predicted": len(candidates),
                    "matched": len(errors),
                    "errors_m": errors,
                }
            rows.append(record)
        totals = {
            "hidden": sum(r["hidden"] for r in rows),
            "visible": sum(r["visible"] for r in rows),
        }
        for m in ("same_row", "cross_row"):
            n = sum(r[m]["predicted"] for r in rows)
            errors = [e for r in rows for e in r[m]["errors_m"]]
            totals[m] = {
                "predicted": n,
                "matched": len(errors),
                "precision": len(errors) / n if n else None,
                "recall": len(errors) / totals["hidden"] if totals["hidden"] else None,
                "median_matched_center_error_m": np.median(errors) if errors else None,
                "buildings_with_predictions": sum(
                    bool(r[m]["predicted"]) for r in rows
                ),
            }
        out[mask] = {"totals": totals, "per_building": rows}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    receipt = {}
    used = set()
    for tag, path in (("development", a.development), ("transfer", a.transfer)):
        buildings, counts = read(path)
        duplicate = sorted(used.intersection(buildings))
        for id_ in duplicate:
            del buildings[id_]
        used.update(buildings)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt[tag] = {
            "file": path.name,
            "sha256": digest,
            "inventory": counts,
            "with_geometry_after_dedup": len(buildings),
            "duplicate_buildings": duplicate,
            "masks": evaluate(buildings),
        }
    write_json(a.output, receipt)
