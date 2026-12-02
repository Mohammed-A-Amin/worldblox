"""Attach a measured exterior using stereo 3D controls on its stair and separate aerial coordinates."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from reconstruct import CAMPUS, HERE, ROOT, SOURCE, digest, read, unit, write

from worldblox.grid import Grid
from worldblox.survey import HALO, _fingerprint

sys.path.insert(0, str(HERE / "stair-check"))
from measure import Cameras


def grid_xy(reg, chip):
    p = (
        np.array(reg["world_origin"])
        + (chip[0] - 460) * 0.05 * np.array(reg["world_axes"][0])
        + (chip[1] - 60) * 0.05 * np.array(reg["world_axes"][2])
    )
    return p[[0, 2]]


def fit():
    reg = read(HERE / "construction.json")
    marks = read(HERE / "toe-2020.json")["pixel_xy"]
    labels = read(HERE / "stair-check/labels.json")
    camera = Cameras()
    keys = list(marks)
    points = np.array(
        [
            camera.triangulate({int(k): v for k, v in labels[key].items()})
            for key in keys
        ]
    )
    target = np.array([grid_xy(reg, marks[key]) for key in keys])
    center = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - center)
    if singular[1] < 0.1:
        raise ValueError("Stair toe is too straight to estimate the vertical")
    up = axes[-1]
    if up @ reg["height_axis"] < 0:
        up = -up
    side = points[-1] - points[0]
    side = unit(side - up * (side @ up))
    out = unit(np.cross(side, up))
    if out @ np.array(reg["local_axes"])[2] < 0:
        out = -out
    tangent = np.array([side, out])
    a = (points - center) @ tangent.T
    b = target - target.mean(axis=0)
    u, sv, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    if np.linalg.det(r) <= 0:
        raise ValueError("Mirrored geographic control")
    scale = sv.sum() / (a * a).sum()
    frame = np.column_stack([(tangent.T @ r)[:, 0], up, (tangent.T @ r)[:, 1]])
    q = np.floor(target + HALO).astype(int)
    path = (
        Path(".cache/worldblox/survey/derived")
        / _fingerprint(Grid())
        / SOURCE
        / "raster.npz"
    )
    with np.load(path) as data:
        ground = data["ground"]
        samples = [ground[z - 1 : z + 2, x - 1 : x + 2] for x, z in q]
    values = [
        None if not np.isfinite(p).any() else float(np.nanmedian(p)) for p in samples
    ]
    valid = [t for t in values if t is not None]
    if len(valid) < 2:
        raise ValueError("Insufficient ground at toe")
    target_center = np.array(
        [target[:, 0].mean(), np.median(valid), target[:, 1].mean()]
    )
    image_origin = np.array(reg["point_origin"])
    raw_to_w0 = np.array(reg["local_axes"]).T @ np.array(reg["world_axes"])
    world_refit_rotation = raw_to_w0.T @ frame
    ratio = scale / reg["metric_scale"]
    t = (
        target_center
        + (image_origin - center) @ frame * scale
        - np.array(reg["world_origin"]) @ world_refit_rotation * ratio
    )
    origin = np.array(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    sha = {}
    for key in reg["exports"]:
        mesh = trimesh.load(ROOT / (key + ".glb"), force="scene").to_geometry()
        mesh.vertices = (
            (mesh.vertices + origin) @ world_refit_rotation * ratio + t - origin
        )
        dest = ROOT / (key + "-stereo-controls.glb")
        mesh.export(dest)
        sha[key] = digest(dest)
    mapped = scale * (points - center) @ frame + target_center
    anchors = {}
    for i, key in enumerate(keys):
        anchors[key] = {
            "xyz_source": points[i].tolist(),
            "xyz_world": mapped[i].tolist(),
            "target_east_south": target[i].tolist(),
            "residual_horizontal_m": float(
                np.linalg.norm(mapped[i, [0, 2]] - target[i])
            ),
            "ground_m": values[i],
        }
    result = {
        "previous": digest(HERE / "construction.json"),
        "toe_marks": digest(HERE / "toe-2020.json"),
        "source_controls": anchors,
        "world_refit_rotation": world_refit_rotation.tolist(),
        "world_refit_translation": t.tolist(),
        "world_refit_scale": ratio,
        "corrected_meters_per_local_unit": float(scale),
        "exports": sha,
        "source_plane_rms_m": float(
            np.sqrt(np.mean(((points - center) @ up * scale) ** 2))
        ),
        "provenance": "Uniform-scale horizontal camera-to-orthophoto fit with triangulated same-height step corners. The classified construction ground sets absolute vertical offset.",
    }
    write(HERE / "toe-fit.json", result)
    print(
        "scale",
        scale,
        "horizontal residual",
        [round(v["residual_horizontal_m"], 3) for v in anchors.values()],
    )


if __name__ == "__main__":
    fit()
