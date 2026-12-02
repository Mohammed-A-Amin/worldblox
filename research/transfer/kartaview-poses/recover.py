"""Evaluate shared intrinsics and a forward-motion seed on frozen worldwide-catalog imagery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pycolmap as pc
from PIL import Image

ROOT = Path("build/kartaview-facades")
OUT = Path("build/kartaview-reseed")
CACHE = Path(".cache/kartaview-facades")


def locate(model, db, held):
    images = {im.name: im for im in db.read_all_images()}
    rows = []
    for name in held:
        im = images[name]
        observations = {}
        for idx in model.reg_image_ids():
            train = model.image(idx)
            pairs = db.read_two_view_geometry(
                im.image_id, images[train.name].image_id
            ).inlier_matches
            for h, t in pairs:
                point = train.points2D[t]
                if point.has_point3D():
                    observations.setdefault(int(h), set()).add(point.point3D_id)
        unique = [
            (h, next(iter(v))) for h, v in sorted(observations.items()) if len(v) == 1
        ]
        ids = [v for _, v in unique]
        repeats, counts = np.unique(ids, return_counts=True)
        duplicated = set(repeats[counts > 1])
        unique = [(h, v) for h, v in unique if v not in duplicated]
        row = {"photo": name, "matches": len(unique)}
        if len(unique) >= 15:
            keypoints = db.read_keypoints(im.image_id)
            xy = np.array([keypoints[h, :2] for h, _ in unique])
            xyz = np.array([model.point3D(v).xyz for _, v in unique])
            train = np.arange(len(xy)) % 3 != 0
            cam = next(iter(model.cameras.values()))
            pose = pc.estimate_and_refine_absolute_pose(
                xy[train],
                xyz[train],
                cam,
                estimation_options={"ransac": {"max_error": 4, "random_seed": 42}},
            )
            if pose:
                pts = pose["cam_from_world"] * xyz[~train]
                pred = cam.img_from_cam(pts)
                err = np.linalg.norm(pred - xy[~train], axis=1)
                row.update(
                    local_center=pose["cam_from_world"].inverse().translation.tolist(),
                    fit_inliers=pose["num_inliers"],
                    unused_matches=len(err),
                    unused_ok_4px=int(np.sum((pts[:, 2] > 0) & (err < 4))),
                    unused_median_error_px=float(np.median(err))
                    if np.isfinite(err).all()
                    else None,
                )
        rows.append(row)
    return rows


def main(site):
    packet = json.loads((ROOT / site / "frozen_fit_packet.json").read_text())
    out = OUT / site
    out.mkdir(parents=True, exist_ok=False)
    images = out / "images"
    images.mkdir()
    paths = []
    for field in ("construction", "reserved_for_future_review"):
        names = []
        for r in packet[field]:
            data = CACHE / (r["sha1"] + ".jpg")
            if hashlib.sha256(data.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(r["id"])
            with Image.open(data) as src:
                if src.width * 9 != src.height * 16:
                    raise ValueError("Unexpected aspect ratio")
                name = r["id"] + ".png"
                src.resize((1280, 720), Image.Resampling.LANCZOS).save(images / name)
            names.append(name)
        paths.append(names)
    db = out / "matching.db"

    def extract(names):
        pc.extract_features(
            db,
            images,
            image_names=names,
            camera_mode=pc.CameraMode.SINGLE,
            extraction_options={"num_threads": 4},
            device=pc.Device.cpu,
        )
        pc.match_exhaustive(
            db,
            matching_options={"num_threads": 4},
            verification_options={"ransac": {"random_seed": 42}},
            device=pc.Device.cpu,
        )

    extract(paths[0])
    rows = []
    models = []
    for label, mapper in [
        ("shared", {}),
        (
            "forward",
            {
                "init_min_tri_angle": 4.0,
                "init_max_forward_motion": 0.999,
                "init_min_num_inliers": 40,
            },
        ),
    ]:
        sparse = out / label
        sparse.mkdir()
        result = pc.incremental_mapping(
            db,
            images,
            sparse,
            options={
                "num_threads": 4,
                "random_seed": 42,
                "min_model_size": 3,
                "mapper": mapper,
            },
        )
        components = [
            {
                "cameras": m.num_reg_images(),
                "points": m.num_points3D(),
                "reprojection_error_px": m.compute_mean_reprojection_error(),
            }
            for m in result.values()
        ]
        rows.append({"variant": label, "components": components})
        models.append(
            max(result.values(), key=lambda m: (m.num_reg_images(), m.num_points3D()))
            if result
            else None
        )
    # Only after both constructions are finished, introduce the disjoint capture year.
    extract(paths[1])
    with pc.Database.open(db) as d:
        for row, m in zip(rows, models):
            row["held_camera_tests"] = locate(m, d, paths[1]) if m else []
    (out / "result.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site")
    main(parser.parse_args().site)
