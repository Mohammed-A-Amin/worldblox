"""Check whether a shared-lens view graph can reconstruct either drive without an incremental initialization pair."""

import json
import sqlite3

import numpy as np
import pycolmap as colmap

from metadata import HERE, OUT


def main():
    root = OUT / "colmap-drive-calibration"
    target = root / "global"
    target.mkdir()
    db = root / "colmap.db"
    opt = colmap.GlobalPipelineOptions()
    opt.num_threads, opt.random_seed = 4, 42
    opt.mapper.global_positioning.use_gpu = False
    opt.mapper.bundle_adjustment.ceres.use_gpu = False
    models = colmap.global_mapping(db, root / "images", target, opt)
    info = []
    for i, m in models.items():
        cams = {
            m.image(n).name: m.image(n).projection_center().tolist()
            for n in m.reg_image_ids()
        }
        info.append(
            {
                "component": i,
                "cameras": cams,
                "sparse_points": m.num_points3D(),
                "internal_reprojection_px": m.compute_mean_reprojection_error(),
                "track_length": m.compute_mean_track_length(),
                "parameters": {k: v.params.tolist() for k, v in m.cameras.items()},
            }
        )
    with sqlite3.connect(db) as sql:
        priors = [
            {
                "camera": i,
                "width": w,
                "estimated_focal_px": float(np.frombuffer(data, dtype=np.float64)[0]),
            }
            for i, w, data in sql.execute("SELECT camera_id,width,params FROM cameras")
        ]
    report = {
        "components": info,
        "view_graph_focal_priors": priors,
        "construction_images": 10,
        "reserved_images_read": 0,
    }
    (HERE / "global-fit.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
