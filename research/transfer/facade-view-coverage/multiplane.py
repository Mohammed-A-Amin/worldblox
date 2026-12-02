"""Search unmatched cross-camera tracks on separately supported wall planes."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from experiment import (
    ETH,
    HERE,
    OUT,
    SELECTION,
    grade_selection,
    read,
    write_json,
    write_mesh,
)
from fit import DATA, cameras, project, ties
from geometry import STEREO, VIEWS
from PIL import Image
from plane_sweep import candidate, corners, dominant_vertical_plane, patch_pixels
from shapely.geometry import Polygon, box


def surfaces(names, cams, boxes, points, prior):
    if prior is None:
        return []
    planes = [(np.asarray(prior["normal"]), np.asarray(prior["center"]), prior)]
    rest = points
    while len(planes) < 4:
        normal, center, _ = planes[-1]
        rest = rest[abs((rest - center) @ normal) > 0.20]
        if len(rest) < 12:
            break
        found = []
        for k in names:
            uv, depth = project(cams[k]["P"], rest)
            bounds = [np.array(v["box"]) for v in boxes[k]["windows"]]
            proposal = dominant_vertical_plane(rest[depth > 0], uv[depth > 0], bounds)
            if proposal is not None:
                found.append(proposal)
        if not found:
            break
        planes.append(max(found, key=lambda p: p[2]["plane_inliers"]))
    return planes


def local_support(points, uv, depths, bounds, normal, center, *, min_cells=4):
    span = bounds[2:] - bounds[:2]
    relative = abs((uv - (bounds[:2] + bounds[2:]) / 2) / span)
    ring = (relative.max(axis=1) <= 0.85) & (relative.max(axis=1) >= 0.38)
    close = ring & (depths > 0) & (abs((points - center) @ normal) <= 0.15)
    return close.sum() >= min_cells and (np.ptp(uv[close], axis=0) >= 0.25 * span).all()


def shape(cam, quad, size):
    xy, depth = project(cam["P"], quad)
    if depth.min() <= 0:
        return Polygon()
    return Polygon(xy).intersection(box(0, 0, *size))


def duplicate(quad, openings, cams, boxes):
    footprints = {k: shape(cam, quad, boxes[k]["size"]) for k, cam in cams.items()}
    for op in openings:
        votes = 0
        for k, p in footprints.items():
            if not p.area:
                continue
            q = shape(cams[k], np.array(op["corners_m"]), boxes[k]["size"])
            if q.area and p.intersection(q).area > 0.5 * p.union(q).area:
                votes += 1
        if votes >= 2:
            return True
    return False


def expand(initial, boxes, cams, points, planes, photos):
    names = initial["construction_views"]
    openings = list(initial["openings"])
    used = {k: set() for k in names}
    for v in openings:
        used[names[0]].add(v["source_index"])
        for k, i in v["peer_box_indices"].items():
            used[k].add(i)
    reasons = Counter()
    for origin, source in enumerate(names):
        peers = [source, *(n for n in names if n != source)]
        uv, depth = project(cams[source]["P"], points)
        for i, det in enumerate(boxes[source]["windows"]):
            if i in used[source]:
                continue
            bounds = np.array(det["box"])
            px = corners(bounds)
            patches, values = patch_pixels(photos[source], bounds)
            if len(values) < 4:
                reasons["insufficient_texture"] += 1
                continue
            choices = []
            for index, (normal, center, _) in enumerate(planes):
                if not local_support(points, uv, depth, bounds, normal, center):
                    continue
                for offset in (0, -0.12, 0.12):
                    hit = candidate(
                        center,
                        normal,
                        offset,
                        px,
                        source,
                        peers,
                        cams,
                        boxes,
                        used,
                        photos,
                        patches,
                        values,
                    )
                    if hit is not None:
                        choices.append((hit[0], index, normal, hit))
            if not choices:
                reasons["no_supported_peer_fit"] += 1
                continue
            choices.sort(key=lambda r: -r[0])
            merit, index, normal, (_, _, quad, matching) = choices[0]
            if any(
                merit - other[0] < 0.015
                and np.linalg.norm(quad.mean(0) - other[3][2].mean(0)) > 0.3
                for other in choices[1:]
            ):
                reasons["ambiguous_depth"] += 1
                continue
            if duplicate(quad, openings, cams, boxes):
                reasons["duplicate"] += 1
                continue
            track = {
                k: rec["peer_index"]
                for k, rec in matching.items()
                if "peer_index" in rec
            }
            if not track:
                raise ValueError("Uncorroborated opening")
            openings.append(
                {
                    "source_index": (origin + 1) * 1000 + i,
                    "source_camera": source,
                    "detection_index": i,
                    "peer_box_indices": track,
                    "corners_m": quad.tolist(),
                    "plane_index": index,
                    "score": merit,
                    "plane_normal": normal.tolist(),
                    "width_m": float(np.linalg.norm(quad[1] - quad[0])),
                    "height_m": float(np.linalg.norm(quad[3] - quad[0])),
                }
            )
            used[source].add(i)
            for k, j in track.items():
                used[k].add(j)
            reasons["accepted"] += 1
    return {
        "construction_views": names,
        "openings": openings,
        "decisions": dict(reasons),
        "plane_count": len(planes),
    }


def study(group, subset, paths, tests, areas, corners_gt, scan):
    start = perf_counter()
    base, initial, boxes = (read(p) for p in paths)
    names = base["construction_views"]
    cams = cameras(names, {k: boxes[k]["size"] for k in names})
    points, _ = ties(names, cams, boxes)
    planes = surfaces(names, cams, boxes, points, base.get("shared_prior"))
    images = {}
    for k in names:
        img = Image.open(DATA / "images/dslr_images_undistorted" / k).convert("L")
        img.thumbnail(boxes[k]["size"], Image.Resampling.LANCZOS)
        images[k] = np.asarray(img)
    out = {
        "original": len(initial["openings"]),
        "planes": [p[2] for p in planes],
        "source_passes": 3,
        "prepare_seconds": perf_counter() - start,
        "arms": {},
    }
    for tag, active in (("first", planes[:1]), ("multiple", planes)):
        stamp = perf_counter()
        g = expand(initial, boxes, cams, points, active, images)
        mesh = OUT / (subset + "-" + group + "-" + tag + ".glb")
        write_mesh(g, mesh)
        write_json(mesh.with_suffix(".json"), g)
        seconds = perf_counter() - stamp
        measurements = [
            grade_selection.run(
                group, tag, k, mesh, areas, corners_gt, scan, geometry=g
            )
            for k in tests
        ]
        out["arms"][tag] = {
            "new": len(g["openings"]) - out["original"],
            "measurements": measurements,
            "decisions": g["decisions"],
            "search_seconds": seconds,
            "sha256": g.get("mesh_sha256"),
        }
    return out


if __name__ == "__main__":
    sel = read(HERE / "selection.json")
    areas = {
        **read(SELECTION / "evaluation-areas.json"),
        **read(HERE / "reserved-labels.json"),
    }
    marks, scan = (
        read(STEREO / "heldout-corners.json"),
        read(STEREO / "scan-corners.json"),
    )
    result = {}
    for group in ("existing", "nearest", "coverage"):
        paths = [
            OUT / (group + "-base.json"),
            OUT / (group + "-geometry.json"),
            ETH / "opposite-boxes.json"
            if group == "existing"
            else OUT / (group + "-boxes.json"),
        ]
        result[group] = study(
            group, "target", paths, [sel["query"], sel["reserved"]], areas, marks, scan
        )
    directory = Path("build/etrims-windows")
    for group, views in VIEWS.items():
        paths = [
            directory / (group + "-full-" + suffix + ".json")
            for suffix in ("base", "emitted", "source")
        ]
        result["original-" + group] = study(
            group,
            "original",
            paths,
            ["DSC_" + i + ".JPG" for i in views],
            areas,
            marks,
            scan,
        )
    write_json(HERE / "planes-results.json", result)
