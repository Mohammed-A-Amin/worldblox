"""Compare photo-derived relief on untouched IDs and the two reserved F32 camera poses."""

import importlib
from pathlib import Path

import numpy as np
import pycolmap
import shapely
import trimesh
from frame import CAL, HERE, OUT, w06

wgrade = importlib.import_module("grade")
ray_dist = importlib.import_module("evaluate").ray_dist


def main():
    seal = w06.read(HERE / "construction.json")
    frame = w06.read(HERE / "frame.json")
    if w06.digest(HERE / "frame.json") != seal["frame_sha256"]:
        raise ValueError("Changed study frame")
    reg = frame | frame["W09_compat"]
    rec = pycolmap.Reconstruction(CAL)
    pts = rec.points3D
    ids = np.array(
        sorted(
            i
            for i, p in pts.items()
            if i % 5 == 0 and p.error <= 1.5 and p.track.length() >= 3
        )
    )
    local = w06.local_xyz(np.array([pts[int(i)].xyz for i in ids]), reg)
    take = w06.eligibility(local, reg)
    ids = ids[take]
    local = local[take]
    pooled = w06.pool(local, 0.10)
    stat = {}
    pred = {}
    area = {}
    camera = {}
    to_source = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    images = {Path(i.name).name: i for i in rec.images.values()}
    eyes = []
    targets = []
    rays = []
    for name in frame["f32_held_names"]:
        im = images[name]
        visible = np.array([p.point3D_id for p in im.points2D if p.has_point3D()])
        visible = np.intersect1d(visible, ids)
        ix = np.searchsorted(ids, visible)
        eyes.append(w06.local_xyz(im.projection_center(), reg))
        targets.append(local[ix])
        rays.append(len(ix))
    obs = np.concatenate(
        [np.linalg.norm(q - eye, axis=1) for eye, q in zip(eyes, targets, strict=True)]
    )
    camera_predictions = {}
    for k, sha in seal["exports"].items():
        path = OUT / (k + ".glb")
        if w06.digest(path) != sha:
            raise ValueError(f"Changed sealed geometry {k}")
        m = trimesh.load(path, force="scene").to_geometry()
        m = trimesh.Trimesh(
            w06.local_xyz(m.vertices @ to_source, reg), m.faces, process=False
        )
        pred[k], conflicts = wgrade.intersect(m.triangles, pooled[:, :2])
        stat[k] = dict(wgrade.statistics(pooled[:, 2], pred[k]), ambiguous=conflicts)
        area[k] = float(shapely.union_all(shapely.polygons(m.triangles[:, :, :2])).area)
        p = np.concatenate(
            [ray_dist(m, eye, q) for eye, q in zip(eyes, targets, strict=True)]
        )
        camera_predictions[k] = p
        camera[k] = {
            "total": len(p),
            "missing": int((~np.isfinite(p)).sum()),
            "premature_over_25cm": int((obs - p > 0.25).sum()),
            "within_25cm": int((abs(obs - p) <= 0.25).sum()),
            "late_over_25cm": int((p - obs > 0.25).sum()),
        }
    new = np.isfinite(pred["guarded"]) & ~np.isfinite(pred["sparse"])
    both = np.isfinite(pred["sparse"]) & np.isfinite(pred["guarded"])
    stat["new_guarded_only"] = {
        k: wgrade.statistics(pooled[new, 2], p[new]) for k, p in pred.items()
    }
    stat["common_vs_sparse"] = {
        "sites": int(both.sum()),
        "changed_over_1mm": int(
            (abs(pred["guarded"][both] - pred["sparse"][both]) > 0.001).sum()
        ),
        "lost_original": int(
            (np.isfinite(pred["sparse"]) & ~np.isfinite(pred["guarded"])).sum()
        ),
    }
    old = camera_predictions["sparse"]
    newr = camera_predictions["guarded"]
    cs = {
        "new_premature": int(((obs - newr > 0.25) & ~(obs - old > 0.25)).sum()),
        "rays_gaining_a_hit": int((~np.isfinite(old) & np.isfinite(newr)).sum()),
    }
    w06.write(
        HERE / "photo-grade.json",
        {
            "constructor_sha256": w06.digest(HERE / "construction.json"),
            "original_envelope_m2": 96.0,
            "projected_covered_m2": area,
            "native_wall_normals": stat,
            "raw_eligible_held_tracks": len(ids),
            "held_f32_observations_by_camera": dict(
                zip(frame["f32_held_names"], rays, strict=True)
            ),
            "held_f32_checks": camera,
            "guarded_vs_sparse_camera": cs,
        },
    )
    print(
        "held",
        stat["sparse"],
        stat["guarded"],
        "new",
        stat["new_guarded_only"]["guarded"],
        "area",
        area,
        "rays",
        camera,
        flush=True,
    )


if __name__ == "__main__":
    main()
