"""Last-mile observability of direct wall-zone ties in the globally recovered camera model."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycolmap as cm

from metadata import HERE, OUT


def components(edges):
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    unseen = set(neighbors)
    while unseen:
        start = min(unseen)
        stack, seen = [start], {start}
        while stack:
            for v in neighbors[stack.pop()] - seen:
                stack.append(v)
                seen.add(v)
        unseen -= seen
        yield sorted(seen)


def intersect(rays, centers):
    proj = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    return np.linalg.lstsq(
        proj.sum(0), np.einsum("nij,nj->i", proj, centers), rcond=None
    )[0]


def main():
    m = cm.Reconstruction(OUT / "colmap-drive-calibration/global/0")
    views = {Path(m.image(i).name).stem: m.image(i) for i in m.reg_image_ids()}
    records = json.loads((HERE / "bridge-matches.json").read_bytes())["comparisons"]
    edges = []
    for r in records:
        name1, name2 = r["ids"]
        if name1 not in views or name2 not in views:
            continue
        xy = r["architectural_homography"].get("inlier_uv_pairs", [])
        for a, b in xy:
            # Identical SIFT positions may have multiple dominant orientations.
            edges.append(((name1, *np.round(a, 1)), (name2, *np.round(b, 1))))
    candidates = []
    for obs in components(edges):
        ids = [v[0] for v in obs]
        if len(set(ids)) != len(ids):
            continue
        points, rays, centers = [], [], []
        for i, x, y in obs:
            im = views[i]
            uv = np.array([x, y]) * 3072 / 1600
            points.append(uv)
            cam = im.camera
            norm = cam.cam_from_img(uv)
            ray = im.cam_from_world().rotation.matrix().T @ np.array([*norm, 1.0])
            rays.append(ray / np.linalg.norm(ray))
            centers.append(im.projection_center())
        rays, centers = np.array(rays), np.array(centers)
        xyz = intersect(rays, centers)
        angles = np.rad2deg(np.arccos(np.clip(rays @ rays.T, -1, 1)))
        sensors = [views[n].cam_from_world() * xyz for n in ids]
        if any(p[2] <= 0 for p in sensors):
            candidates.append({"views": ids, "front_of_all_cameras": False})
            continue
        errors = [
            float(np.linalg.norm(views[n].camera.img_from_cam(p_cam) - p))
            for n, p_cam, p in zip(ids, sensors, points)
        ]
        cand = {
            "views": ids,
            "front_of_all_cameras": True,
            "max_pair_ray_angle_deg": float(angles.max()),
            "max_reprojection_original_px": max(errors),
            "pixel_observations": [v.tolist() for v in points],
            "xyz_relative": xyz.tolist(),
        }
        cand["passed_two_view_numeric"] = bool(
            cand["max_pair_ray_angle_deg"] >= 2
            and max(errors) <= 4
            and np.median(errors) <= 2
        )
        if len(ids) >= 3:
            independent = []
            for i, k in enumerate(ids):
                keep = np.arange(len(ids)) != i
                q = intersect(rays[keep], centers[keep])
                camera_q = views[k].cam_from_world() * q
                independent.append(
                    float(
                        np.linalg.norm(
                            views[k].camera.img_from_cam(camera_q) - points[i]
                        )
                    )
                    if camera_q[2] > 0
                    else None
                )
            cand["leave_one_view_out_px"] = independent
        candidates.append(cand)
    output = {
        "attribution": "Diagnostic direct SIFT ties in previously drawn building zones; includes glass entrance, masonry and adjoining faces; repeated textures/occluders and target-plane identity remain unresolved. Pixel consistency can be checked in an independent third view only when the same coordinate track extends to that view.",
        "candidates": candidates,
    }
    (HERE / "direct-triangulation.json").write_text(
        json.dumps(output, indent=1, sort_keys=True) + "\n"
    )
    print(
        len(candidates),
        sum(v.get("passed_two_view_numeric", False) for v in candidates),
        [v.get("leave_one_view_out_px") for v in candidates if len(v["views"]) >= 3],
    )


if __name__ == "__main__":
    main()
