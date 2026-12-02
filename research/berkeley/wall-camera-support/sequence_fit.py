"""Sensitivity to the unknown lens: share intrinsics within each physical drive and estimate focal length from its view graph."""

import json
import os

import pycolmap as colmap

from metadata import HERE, OUT


def main():
    config = OUT / "colmap-drive-calibration"
    config.mkdir()
    images, sparse = config / "images", config / "sparse"
    images.mkdir()
    sparse.mkdir()
    db = config / "colmap.db"
    rows = []
    for name in ("street", "bridge"):
        rows.extend(json.loads((HERE / (name + "-observations.json")).read_bytes()))
    for r in rows:
        folder = images / r["sequence"]
        folder.mkdir(exist_ok=True)
        os.link(OUT / "street" / (r["id"] + ".jpg"), folder / (r["id"] + ".jpg"))
    colmap.extract_features(
        db,
        images,
        camera_mode=colmap.CameraMode.PER_FOLDER,
        extraction_options={"max_image_size": 2000, "num_threads": 4},
        device=colmap.Device.cpu,
    )
    colmap.match_exhaustive(
        db,
        matching_options={"num_threads": 4},
        verification_options={"ransac": {"random_seed": 42}},
        device=colmap.Device.cpu,
    )
    estimated = colmap.calibrate_view_graph(db, {"random_seed": 42})
    models = colmap.incremental_mapping(
        db,
        images,
        sparse,
        options={"num_threads": 4, "random_seed": 42, "min_model_size": 3},
    )
    components = []
    for k, model in sorted(models.items()):
        reg = sorted(
            (model.image(i).name, model.image(i).projection_center().tolist())
            for i in model.reg_image_ids()
        )
        components.append(
            {
                "component": k,
                "camera_centers_relative": dict(reg),
                "mean_reprojection_px": model.compute_mean_reprojection_error(),
                "sparse_points": model.num_points3D(),
                "mean_track_length": model.compute_mean_track_length(),
                "relative_focal_px": {
                    n: c.focal_length for n, c in model.cameras.items()
                },
            }
        )
    result = {
        "construction_images": len(rows),
        "reserved_images_read": 0,
        "calibration_return": estimated,
        "components": components,
        "absolute_registration": "unavailable unless checked against separate physical controls",
        "assumptions": "Single fixed lens per physical driving sequence, SIMPLE_RADIAL lens and central principal point, COLMAP view-graph intrinsic estimation using construction image matches. GPS, primary/held-out LiDAR and Commons data not read.",
    }
    (HERE / "sequence-calibration.json").write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
