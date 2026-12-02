"""Audit building evidence and GPS conditioning in the relative global SfM model."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pycolmap as cm

from shortlist import Grid, HERE, WOUT, image_sources
from metadata import OUT


def similarity(x, y, query):
    # Orientation-preserving 2D similarity, in east/north metric coordinates.
    a = x[:, 0] + 1j * x[:, 1]
    b = y[:, 0] + 1j * y[:, 1]
    q = query[:, 0] + 1j * query[:, 1]
    a0, b0 = a.mean(), b.mean()
    s = ((a - a0).conj() * (b - b0)).sum() / np.abs(a - a0).dot(np.abs(a - a0))
    v = (q - a0) * s + b0
    return np.stack([v.real, v.imag], axis=1)


def plan_basis(images):
    cams, _ = image_sources(Grid())
    by_id = {c["id"]: c for c in cams}
    gps = np.array([by_id[Path(im.name).stem]["xy"] for im in images]) * [1, -1]
    pts = np.array([im.projection_center() for im in images])
    centered = pts - pts.mean(0)
    _, s, V = np.linalg.svd(centered, full_matrices=False)
    gps_sv = np.linalg.svd(gps - gps.mean(0), compute_uv=False)
    # Approximate up from the mean camera sensor vertical, assuming a level drive.
    # Remove the along-drive component so the road is set horizontal by assumption.
    direction = V[0]
    heading = np.mean(
        [im.cam_from_world().rotation.matrix()[2] for im in images], axis=0
    )
    if direction.dot(heading) < 0:
        direction = -direction
    up = np.mean([-im.cam_from_world().rotation.matrix()[1] for im in images], axis=0)
    up -= direction * up.dot(direction)
    up /= np.linalg.norm(up)
    right = np.cross(direction, up)
    horizontal = np.column_stack([right, direction])
    return pts, gps, horizontal, s, gps_sv


def measure(model):
    inputs = (
        json.loads((HERE / "photo-audit.json").read_bytes())["street_masks"]
        + json.loads((HERE / "bridge-mask.json").read_bytes())["polygons"]
    )
    rows = []
    for key in ("street", "bridge"):
        rows.extend(json.loads((HERE / (key + "-observations.json")).read_bytes()))
    mask_by_id = {
        r["id"]: [np.array(p, np.float32) for p in m]
        for r, m in zip(rows, inputs, strict=True)
    }
    track_rows = []
    hist = Counter()
    for idx, point in model.points3D.items():
        evidence = []
        for obs in point.track.elements:
            im = model.image(obs.image_id)
            ident = Path(im.name).stem
            u = im.points2D[obs.point2D_idx].xy * np.array([1000 / 3072, 563 / 1728])
            if any(
                cv2.pointPolygonTest(p, tuple(u), False) >= 0 for p in mask_by_id[ident]
            ):
                evidence.append({"image": ident, "display_uv": u.tolist()})
        hist[len(evidence)] += 1
        if len(evidence) >= 2:
            track_rows.append(
                {
                    "point_id": idx,
                    "xyz_relative": point.xyz.tolist(),
                    "evidence": evidence,
                    "internal_reprojection_px": point.error,
                }
            )
    images = [model.image(i) for i in model.reg_image_ids()]
    pts, gps, horizontal, s, gps_sv = plan_basis(images)
    flat = pts @ horizontal
    residual = []
    for i in range(len(pts)):
        keep = np.arange(len(pts)) != i
        predicted = similarity(flat[keep], gps[keep], flat[i : i + 1])
        residual.append(float(np.linalg.norm(predicted - gps[i])))
    loo = np.array(residual)
    if track_rows:
        provisional = similarity(
            flat, gps, np.array([t["xyz_relative"] for t in track_rows]) @ horizontal
        ) * [1, -1]
        target = json.loads((HERE / "anchored-shortlist.json").read_bytes())["target"]
        edge = json.loads((WOUT / "edges.json").read_bytes())["features"][
            target["wall"]
        ]
        for t, pos in zip(track_rows, provisional):
            off = pos - np.asarray(edge["start"])
            t["provisional_local_xz_m"] = pos.tolist()
            t["provisional_mapped_axis_along_normal_m"] = [
                float(off @ np.asarray(edge[k])) for k in ("axis", "outward")
            ]
    return {
        "total": model.num_points3D(),
        "visible_permanent_architecture_views_per_track_histogram": dict(hist),
        "multi_observation_building_tracks": track_rows,
        "basis_assumptions": "Horizontal drive and image-up axes; initial 2D similarity uses all five published GPS stations. This estimate lacks surveyed ground control, camera altitude and a verified facade axis association; positions are diagnostic only.",
        "camera_track_singular_values_relative": s.tolist(),
        "published_GPS_plan_singular_values_m": gps_sv.tolist(),
        "leave_one_camera_GPS_out_horizontal_error_m": residual,
        "mean_loo_GPS_m": float(loo.mean()),
        "max_loo_GPS_m": float(loo.max()),
    }


def main():
    data = json.loads((HERE / "global-fit.json").read_bytes())
    result = [
        measure(
            cm.Reconstruction(
                OUT / "colmap-drive-calibration/global" / str(r["component"])
            )
        )
        for r in data["components"]
    ]
    (HERE / "track-audit.json").write_text(
        json.dumps(result, sort_keys=True, indent=1) + "\n"
    )
    for r in result:
        print(
            r["visible_permanent_architecture_views_per_track_histogram"],
            r["mean_loo_GPS_m"],
            r["camera_track_singular_values_relative"],
            [
                (t["point_id"], t["provisional_mapped_axis_along_normal_m"])
                for t in r["multi_observation_building_tracks"]
            ],
        )


if __name__ == "__main__":
    main()
