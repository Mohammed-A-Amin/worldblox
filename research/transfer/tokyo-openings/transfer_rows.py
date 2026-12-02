"""Test shared row translations on two exposed Tokyo files and two new Osaka files."""

import argparse
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from evaluate import GML, MATCH_M, proposals, read, split, wall_groups
from pyproj import Transformer
from scipy.spatial import cKDTree

from worldblox.export import write_json


def regional_projection(path):
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == GML + "Envelope":
            if not node.get("srsName", "").endswith("/6697"):
                raise ValueError("Expected Japanese geographic 3D coordinates")
            _lat, lon, _ = np.fromstring(node.findtext(GML + "lowerCorner"), sep=" ")
            return Transformer.from_crs(
                6668, 32601 + int((lon + 180) // 6), always_xy=True
            )
    raise ValueError("Missing geographic envelope")


def translate_rows(visible):
    predicted = []
    for group in wall_groups(visible, use_source_walls=False):
        normal = group[0].normal
        axis = np.array([-normal[1], normal[0]])
        rows = []
        for w in sorted(group, key=lambda w: w.center[2]):
            if not rows or w.center[2] - rows[-1][0].center[2] > 0.40:
                rows.append([])
            rows[-1].append(w)
        for target in rows:
            if len(target) < 2:
                continue
            positions = np.array([w.center[:2] @ axis for w in target])
            for source in rows:
                if source is target or len(source) < 3:
                    continue
                pairs = []
                for w in source:
                    at = w.center[:2] @ axis
                    i = np.argmin(abs(positions - at))
                    other = target[i]
                    if (
                        abs(positions[i] - at) <= 0.35
                        and abs(w.height - other.height) <= 0.4
                        and abs(w.width - other.width) <= 0.4
                    ):
                        pairs.append((i, other.center - w.center))
                if len({i for i, _ in pairs}) < 2:
                    continue
                offset = np.median([d for _, d in pairs], axis=0)
                for w in source:
                    pt = w.center + offset
                    at = pt[:2] @ axis
                    if (
                        not positions.min() < at < positions.max()
                        or np.min(abs(positions - at)) <= 0.45
                    ):
                        continue
                    if any(np.linalg.norm(pt - q) <= 0.45 for q in predicted):
                        continue
                    predicted.append(pt)
    return predicted


def geometric_matches(candidates, held):
    if not candidates or not held:
        return []
    tree = cKDTree([w.center for w in held])
    pairs = sorted(
        (np.linalg.norm(q - held[j].center), i, j)
        for i, q in enumerate(candidates)
        for j in tree.query_ball_point(q, MATCH_M)
    )
    used_p, used_t = set(), set()
    matched = []
    for dist, i, j in pairs:
        if i not in used_p and j not in used_t:
            matched.append(dist)
            used_p.add(i)
            used_t.add(j)
    return matched


def evaluate(buildings):
    out = {}
    for mask in ("id_dropout", "east_strip"):
        rows = []
        for id_, windows in sorted(buildings.items()):
            hidden = split(windows, mask)
            seen = [w for w, m in zip(windows, hidden, strict=True) if not m]
            held = [w for w, m in zip(windows, hidden, strict=True) if m]
            methods = {
                name: [pt for _, pt in pred] for name, pred in proposals(seen).items()
            }
            methods["row_translation"] = translate_rows(seen)
            east = np.array([w.center[0] for w in windows])
            strip_lo, strip_hi = east.min() + np.ptp(east) * np.array([0.35, 0.65])
            row = {"id": id_, "hidden": len(held), "visible": len(seen), "methods": {}}
            for name, pts in methods.items():
                before = len(pts)
                if mask == "east_strip":
                    pts = [pt for pt in pts if strip_lo <= pt[0] <= strip_hi]
                matches = geometric_matches(pts, held)
                row["methods"][name] = {
                    "predictions_before_visibility_mask": before,
                    "predicted": len(pts),
                    "matched": len(matches),
                    "distance_m": matches,
                }
            rows.append(row)
        total = {
            "hidden": sum(r["hidden"] for r in rows),
            "visible": sum(r["visible"] for r in rows),
        }
        for method in ("same_row", "cross_row", "row_translation"):
            predictions = sum(r["methods"][method]["predicted"] for r in rows)
            distances = [d for r in rows for d in r["methods"][method]["distance_m"]]
            total[method] = {
                "predictions_before_visibility_mask": sum(
                    r["methods"][method]["predictions_before_visibility_mask"]
                    for r in rows
                ),
                "predicted": predictions,
                "matched": len(distances),
                "precision": len(distances) / predictions if predictions else None,
                "recall": len(distances) / total["hidden"] if total["hidden"] else None,
                "buildings_with_matches": sum(
                    bool(r["methods"][method]["distance_m"]) for r in rows
                ),
            }
        out[mask] = {"totals": total, "buildings": rows}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = {}
    used = set()
    for code in ("53394509", "53394600", "52350441", "52350420"):
        path = args.directory / (code + ".gml")
        buildings, inventory = read(path, regional_projection(path))
        duplicate = sorted(used.intersection(buildings))
        for ident in duplicate:
            del buildings[ident]
        used.update(buildings)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        result[code] = {
            "sha256": digest,
            "inventory": inventory,
            "excluded_duplicate_buildings": duplicate,
            "with_observed_openings_after_dedup": len(buildings),
            "masks": evaluate(buildings),
        }
    write_json(args.output, result)
