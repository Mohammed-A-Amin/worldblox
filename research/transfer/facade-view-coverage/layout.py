"""Fit multiple photographic openings to a shared upright wall in calibrated world coordinates."""

from pathlib import Path
from time import perf_counter

import numpy as np
from experiment import (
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
from multiplane import duplicate
from PIL import Image
from plane_sweep import corners, fit_vertical_plane, patch_pixels, patch_scores
from scipy.optimize import least_squares, linear_sum_assignment
from shapely.geometry import Polygon, box


def axes_from_points(points):
    model = fit_vertical_plane(points)
    if model is None:
        return []
    n = model[0].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    return [n, np.array([-n[1], n[0], 0])]


def iou(a, b):
    return a.intersection(b).area / a.union(b).area if a.area and b.area else 0.0


def intersect(cam, rays, normal, distance):
    center = cam["center"] + normal * distance
    if not len(rays):
        return [], center
    dot = rays @ normal
    scales = np.divide(
        distance, dot, out=np.full_like(dot, np.nan), where=abs(dot) > 1e-8
    )
    return [
        cam["center"] + r * t[:, None] if np.all(t > 0) else None
        for r, t in zip(rays, scales, strict=True)
    ], center


def pair_boxes(names, cams, quads, boxes, peer_shapes):
    tracks = {i: {} for i in range(len(quads))}
    for k in names[1:]:
        peers = peer_shapes[k]
        matrix = np.zeros((len(quads), len(peers)))
        frame = box(0, 0, *boxes[k]["size"])
        for i, quad in enumerate(quads):
            if quad is None:
                continue
            p, depth = project(cams[k]["P"], quad)
            if depth.min() <= 0:
                continue
            poly = Polygon(p)
            visible = poly.intersection(frame)
            if not poly.area or visible.area < 0.4 * poly.area:
                continue
            for j, other in enumerate(peers):
                if visible.intersects(other):
                    matrix[i, j] = iou(visible, other)
        good = matrix >= 0.42
        ri, ci = linear_sum_assignment(-(good * (1 + min(matrix.shape) + matrix)))
        for i, j in zip(ri, ci, strict=True):
            if good[i, j]:
                tracks[int(i)][k] = (int(j), float(matrix[i, j]))
    return {i: peers for i, peers in tracks.items() if peers}


def upright(q, normal, names, cam, boxes, ids):
    """Estimate physical side stations by fitting observable 2D bounding envelopes."""
    right = np.cross([0.0, 0.0, 1.0], normal)
    if (q[1] - q[0]) @ right < 0:
        right *= -1
    origin = np.mean(q, axis=0)
    up = np.array([0.0, 0.0, 1.0])
    x = (q - origin) @ right
    z = (q - origin) @ up
    start = np.array([x.min(), z.min(), max(0.05, np.ptp(x)), max(0.05, np.ptp(z))])

    def make(p):
        l, b, w, h = p
        return (
            origin
            + np.array([l, l + w, l + w, l])[:, None] * right
            + np.array([b + h, b + h, b, b])[:, None] * up
        )

    def residual(params):
        vertices = make(params)
        rows = []
        for k in names:
            uv, depth = project(cam[k]["P"], vertices)
            if depth.min() <= 0:
                rows.extend([10] * 4)
                continue
            w, h = boxes[k]["size"]
            extent = np.clip(np.r_[uv.min(0), uv.max(0)], 0, [w, h, w, h])
            det = np.array(boxes[k]["windows"][ids[k]]["box"])
            rows.extend((extent - det) / np.tile(np.maximum(3, det[2:] - det[:2]), 2))
        return rows

    result = least_squares(
        residual,
        start,
        bounds=([-np.inf, -np.inf, 0.03, 0.03], [np.inf] * 4),
        loss="soft_l1",
        f_scale=0.08,
        max_nfev=60,
    )
    return make(result.x)


def select_planes(names, cams, boxes, points, photos):
    ref = names[0]
    refs = [corners(x["box"]) for x in boxes[ref]["windows"]]
    peer_shapes = {k: [box(*r["box"]) for r in boxes[k]["windows"]] for k in names[1:]}
    cam = cams[ref]
    inv_k = np.linalg.inv(cam["K"])
    rays = np.array(
        [np.column_stack([q, np.ones(4)]) @ inv_k.T @ cam["R"] for q in refs]
    )
    selected = []
    for axis in axes_from_points(points):
        candidates = []
        for dist in np.arange(2.0, 24.01, 0.2):
            for sign in (1, -1):
                normal = sign * axis
                quads, center = intersect(cam, rays, normal, dist)
                tracks = pair_boxes(names, cams, quads, boxes, peer_shapes)
                if len(tracks) < 3:
                    continue
                quality = sum(v[1] for peers in tracks.values() for v in peers.values())
                candidates.append(
                    ((len(tracks), quality), normal, center, quads, tracks, float(dist))
                )
        if not candidates:
            continue
        merit, normal, center, quads, tracks, distance = max(
            candidates, key=lambda r: r[0]
        )
        textured = {}
        for i, peers in tracks.items():
            patches, values = patch_pixels(
                photos[ref], np.asarray(boxes[ref]["windows"][i]["box"])
            )
            textured[i] = {}
            if len(values) < 4:
                continue
            for k in peers:
                uv, _ = project(cams[k]["P"], quads[i])
                corr = patch_scores(uv, refs[i], patches, values, photos[k])
                if corr:
                    textured[i][k] = corr["median_zncc"]
        selected.append((merit, normal, center, quads, tracks, textured, distance))
    return sorted(selected, key=lambda r: r[0], reverse=True)


def augment(initial, names, cams, boxes, options, textured_gate):
    ref = names[0]
    out = list(initial["openings"])
    used = {k: set() for k in names}
    for op in out:
        used[ref].add(op["source_index"])
        for k, j in op["peer_box_indices"].items():
            used[k].add(j)
    evidence = []
    for number, (merit, normal, center, quads, tracks, textures, dist) in enumerate(
        options
    ):
        checked = sum(any(z >= 0.55 for z in t.values()) for t in textures.values())
        note = {
            "distance": dist,
            "normal": normal.tolist(),
            "center": center.tolist(),
            "source_support": merit[0],
            "summed_iou": merit[1],
            "independently_textured_tracks": checked,
            "added": 0,
        }
        evidence.append(note)
        if textured_gate and checked < 2:
            continue
        for i, peers in tracks.items():
            if i in used[ref]:
                continue
            ids = {ref: i, **{k: j for k, (j, _) in peers.items() if j not in used[k]}}
            if len(ids) < 2:
                continue
            q = upright(quads[i], normal, list(ids), cams, boxes, ids)
            agrees = {}
            for k, j in ids.items():
                xy, d = project(cams[k]["P"], q)
                bounds = box(*Polygon(xy).bounds).intersection(
                    box(0, 0, *boxes[k]["size"])
                )
                if (
                    min(d) > 0
                    and iou(bounds, box(*boxes[k]["windows"][j]["box"])) >= 0.42
                ):
                    agrees[k] = j
            if ref not in agrees or len(agrees) < 2 or duplicate(q, out, cams, boxes):
                continue
            agree_peers = {k: j for k, j in agrees.items() if k != ref}
            out.append(
                {
                    "source_index": i,
                    "peer_box_indices": agree_peers,
                    "layout_plane": number,
                    "corners_m": q.tolist(),
                    "plane_normal": normal.tolist(),
                    "width_m": float(np.linalg.norm(q[1] - q[0])),
                    "height_m": float(np.linalg.norm(q[3] - q[0])),
                }
            )
            for k, j in agrees.items():
                used[k].add(j)
            note["added"] += 1
    return {"construction_views": names, "openings": out, "planes": evidence}


def study(tag, geometry, boxfile, views, areas, marks, scan):
    start = perf_counter()
    initial, boxes = read(geometry), read(boxfile)
    names = initial["construction_views"]
    if set(views) & set(names):
        raise ValueError("Evaluation image in construction set")
    cams = cameras(names, {k: boxes[k]["size"] for k in names})
    points, _ = ties(names, cams, boxes)
    photos = {}
    for k in names:
        im = Image.open(DATA / "images/dslr_images_undistorted" / k).convert("L")
        im.thumbnail(boxes[k]["size"], Image.Resampling.LANCZOS)
        photos[k] = np.asarray(im)
    options = select_planes(names, cams, boxes, points, photos)
    res = {
        "construction_views": names,
        "baseline_openings": len(initial["openings"]),
        "wall_search_seconds": perf_counter() - start,
        "arms": {},
    }
    for key, gate in (("geometry", False), ("texture", True)):
        g = augment(initial, names, cams, boxes, options, gate)
        mesh = OUT / (tag + "-layout-" + key + ".glb")
        if not g["openings"] and mesh.exists():
            raise ValueError("Stale geometry")
        write_mesh(g, mesh)
        write_json(mesh.with_suffix(".json"), g)
        grades = [
            grade_selection.run(tag, key, k, mesh, areas, marks, scan, geometry=g)
            for k in views
        ]
        res["arms"][key] = {
            "openings": len(g["openings"]),
            "planes": g["planes"],
            "mesh_sha256": g.get("mesh_sha256"),
            "grades": grades,
        }
    print(
        tag,
        [
            (k, [r["matched_boxes"] for r in a["grades"]])
            for k, a in res["arms"].items()
        ],
        flush=True,
    )
    return res


if __name__ == "__main__":
    areas = {
        **read(SELECTION / "evaluation-areas.json"),
        **read(HERE / "reserved-labels.json"),
    }
    marks, scan = (
        read(STEREO / "heldout-corners.json"),
        read(STEREO / "scan-corners.json"),
    )
    out = {}
    for tag in ("anchor307", "anchor308"):
        view = read(HERE / (tag + "-split.json"))["evaluation_image"]
        out[tag] = study(
            tag,
            OUT / (tag + "-geometry.json"),
            OUT / (tag + "-boxes.json"),
            [view],
            areas,
            marks,
            scan,
        )
    o = Path("build/etrims-windows")
    for tag, views in VIEWS.items():
        out[tag] = study(
            tag,
            o / (tag + "-full-emitted.json"),
            o / (tag + "-full-source.json"),
            ["DSC_" + n + ".JPG" for n in views],
            areas,
            marks,
            scan,
        )
    write_json(HERE / "layout-results.json", out)
