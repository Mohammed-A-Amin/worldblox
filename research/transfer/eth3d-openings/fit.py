"""Reconstruct window-front quads only from three calibrated construction photographs."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon, box

HERE = Path(__file__).resolve().parent
DATA = Path("build/eth3d-courtyard/courtyard")
CAL = DATA / "dslr_calibration_undistorted"
SOURCE_TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def cameras(names, pixel_sizes):
    intrinsic = {}
    for line in (CAL / "cameras.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cid, model, w, h, fx, fy, cx, cy = line.split()
        if model != "PINHOLE":
            raise ValueError("Expected undistorted calibrated image")
        intrinsic[cid] = (int(w), int(h), *map(float, (fx, fy, cx, cy)))
    result = {}
    # images.txt alternates camera metadata with observations. Never use a supplied keypoint or track.
    with (CAL / "images.txt").open() as lines:
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            row = line.split()
            next(lines)
            name = Path(row[-1]).name
            if name not in names:
                continue
            w, h, fx, fy, cx, cy = intrinsic[row[8]]
            sx, sy = np.array(pixel_sizes[name]) / [w, h]
            K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
            q = np.array(row[1:5], float)
            rot = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            t = np.array(row[5:8], float)
            result[name] = {
                "P": K @ np.column_stack([rot, t]),
                "K": K,
                "R": rot,
                "center": -rot.T @ t,
            }
    if set(result) != set(names):
        raise ValueError("Missing construction camera")
    return result


def project(P, xyz):
    out = xyz @ P[:, :3].T + P[:, 3]
    return out[:, :2] / out[:, 2, None], out[:, 2]


def ties(names, cams, observations):
    sif = cv2.SIFT_create(nfeatures=12000)
    features = {}
    for name in names:
        file = DATA / "images/dslr_images_undistorted" / name
        if (
            hashlib.sha256(file.read_bytes()).hexdigest()
            != observations[name]["sha256"]
        ):
            raise ValueError("Source mismatch")
        im = Image.open(file).convert("L")
        im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        keys, vec = sif.detectAndCompute(np.asarray(im), None)
        xy = (
            np.asarray([k.pt for k in keys]).reshape(-1, 2)
            * np.array(observations[name]["size"])
            / im.size
        )
        features[name] = xy, vec
    points = []
    counts = {}
    matcher = cv2.BFMatcher()
    for a, b in combinations(names, 2):
        ax, ad = features[a]
        bx, bd = features[b]

        def good(x, y):
            if x is None or y is None or len(y) < 2:
                return set()
            return {
                (m.queryIdx, m.trainIdx)
                for m, n in matcher.knnMatch(x, y, k=2)
                if m.distance < 0.70 * n.distance
            }

        both = sorted(good(ad, bd) & {(y, x) for x, y in good(bd, ad)})
        if not both:
            counts[f"{a}+{b}"] = {"mutual_matches": 0, "triangulated": 0}
            continue
        ia, ib = np.asarray(both).T
        x1, x2 = ax[ia], bx[ib]
        xyz = cv2.triangulatePoints(cams[a]["P"], cams[b]["P"], x1.T, x2.T).T
        xyz = xyz[:, :3] / xyz[:, 3, None]
        p1, z1 = project(cams[a]["P"], xyz)
        p2, z2 = project(cams[b]["P"], xyz)
        d1 = xyz - cams[a]["center"]
        d2 = xyz - cams[b]["center"]
        cosine = (d1 * d2).sum(1) / (
            np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)
        )
        ok = (
            (z1 > 0)
            & (z2 > 0)
            & (np.linalg.norm(p1 - x1, axis=1) < 1.5)
            & (np.linalg.norm(p2 - x2, axis=1) < 1.5)
            & (cosine < np.cos(np.deg2rad(1.0)))
        )
        points.extend(xyz[ok])
        counts[f"{a}+{b}"] = {
            "mutual_matches": len(both),
            "triangulated": int(ok.sum()),
        }
    # Several pairs can observe the same feature. Avoid voting repeatedly per spatial cell.
    all_xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    _, ix = np.unique(np.round(all_xyz / 0.02), axis=0, return_index=True)
    return all_xyz[ix], counts


def plane(xyz, uv, bounds, rng):
    center = (bounds[:2] + bounds[2:]) / 2
    span = bounds[2:] - bounds[:2]
    norm = (uv - center) / span
    # Features in a frame around the window constrain the surrounding masonry plane.
    # Recessed interiors and reflections have unreliable depths.
    outer = (abs(norm) <= 0.80).all(1)
    ring = outer & ~((abs(norm) < 0.38).all(1))
    x = xyz[ring]
    u = uv[ring]
    if len(x) < 12:
        return None
    best = 0
    for _ in range(250):
        a, b, c = x[rng.choice(len(x), 3, replace=False)]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 1e-4:
            continue
        n /= size
        keep = abs((x - a) @ n) < 0.15
        if keep.sum() > best:
            best = int(keep.sum())
            selected = keep
    if best < 12:
        return None
    selected_points = x[selected]
    ctr = selected_points.mean(0)
    _, _, v = np.linalg.svd(selected_points - ctr, full_matrices=False)
    n = v[-1]
    inliers = abs((x - ctr) @ n) < 0.15
    if inliers.sum() < 12 or (np.ptp(u[inliers], axis=0) < 0.35 * span).any():
        return None
    return (
        n,
        ctr,
        {
            "ties": len(x),
            "inliers": int(inliers.sum()),
            "p90_inlier_distance_m": float(
                np.quantile(abs((x[inliers] - ctr) @ n), 0.9)
            ),
        },
    )


def lift(corners, cam, n, ctr):
    rays = (
        np.column_stack([corners, np.ones(len(corners))])
        @ np.linalg.inv(cam["K"]).T
        @ cam["R"]
    )
    t = ((ctr - cam["center"]) @ n) / (rays @ n)
    return cam["center"] + rays * t[:, None] if (t > 0).all() else None


def fit(boxes, split_path=HERE / "split.json", measurements=None):
    names = json.loads(split_path.read_bytes())["construction"]
    if set(boxes) != set(names):
        raise ValueError("Only frozen construction views are accepted")
    cams = cameras(names, {n: boxes[n]["size"] for n in names})
    xyz, pairs = measurements if measurements is not None else ties(names, cams, boxes)
    source = names[0]
    uv, depth = project(cams[source]["P"], xyz)
    outputs = []
    attempts = []
    rng = np.random.default_rng(1810)
    used = {k: set() for k in names[1:]}
    for idx, det in enumerate(boxes[source]["windows"]):
        bounds = np.asarray(det["box"])
        x1, y1, x2, y2 = bounds
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        record = {
            "source_box": bounds.tolist(),
            "source_index": idx,
            "status": "insufficient_plane_support",
        }
        attempts.append(record)
        model = plane(xyz[depth > 0], uv[depth > 0], bounds, rng)
        if model is None:
            continue
        n, ctr, stats = model
        quad = lift(corners, cams[source], n, ctr)
        record["plane"] = stats
        if quad is None:
            continue
        matching = {}
        for other in names[1:]:
            pp, dd = project(cams[other]["P"], quad)
            if dd.min() <= 0:
                continue
            poly = Polygon(pp).buffer(0)
            ious = []
            for j, d in enumerate(boxes[other]["windows"]):
                b = box(*d["box"])
                overlap = poly.intersection(b).area
                if j not in used[other]:
                    ious.append((overlap / (poly.area + b.area - overlap), j))
            if ious:
                matching[other] = max(ious)
        record["best_peer_iou"] = {k: float(v[0]) for k, v in matching.items()}
        record["status"] = "insufficient_three_view_consensus"
        if len(matching) != 2 or any(iou < 0.42 for iou, j in matching.values()):
            continue
        for k, (iou, j) in matching.items():
            used[k].add(j)
        record["status"] = "accepted"
        outputs.append(
            {
                "corners_m": quad.tolist(),
                "plane_normal": n.tolist(),
                "source_index": idx,
                "peer_box_indices": {k: v[1] for k, v in matching.items()},
                "width_m": float(np.linalg.norm(quad[1] - quad[0])),
                "height_m": float(np.linalg.norm(quad[3] - quad[0])),
            }
        )
    return {
        "construction_views": names,
        "triangulation": pairs,
        "unique_2cm_tie_points": len(xyz),
        "attempts": attempts,
        "openings": outputs,
    }


def write_mesh(out, meshpath):
    out["calibration_sha256"] = {
        f: hashlib.sha256((CAL / f).read_bytes()).hexdigest()
        for f in ("cameras.txt", "images.txt")
    }
    if out["openings"]:
        scene = trimesh.Scene()
        for i, r in enumerate(out["openings"]):
            q = np.asarray(r["corners_m"]) @ SOURCE_TO_GLTF.T
            m = trimesh.Trimesh(q, [[0, 1, 2], [0, 2, 3]], process=False)
            m.visual = trimesh.visual.texture.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(doubleSided=True)
            )

            scene.add_geometry(m, node_name=f"opening_{i}", geom_name=f"opening_{i}")
        meshpath.write_bytes(scene.export(file_type="glb"))
        out["mesh_space"] = "glTF metres Y upward: source (x,y,z) becomes (x,z,-y)."
        out["mesh_sha256"] = hashlib.sha256(meshpath.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=HERE / "split.json")
    args = parser.parse_args()
    out = fit(json.loads(args.boxes.read_bytes()), args.split)
    write_mesh(out, args.mesh)
    args.output.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
