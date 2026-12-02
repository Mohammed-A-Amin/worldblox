"""Refit the capture's geographic similarity from identified ground features in two sources."""

from pathlib import Path

import numpy as np
import trimesh
from reconstruct import (
    CAMPUS,
    HERE,
    ROOT,
    SOURCE,
    digest,
    load_split,
    local_xyz,
    read,
    write,
)
from scipy.spatial import cKDTree

from worldblox.grid import Grid
from worldblox.survey import HALO, _fingerprint


def similarity(source, target):
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    if s[0] <= 1e-12 or s[1] < 1e-5 * s[0]:
        raise ValueError("Collinear geographic control")
    r = (u * sign) @ vt
    scale = float((s @ sign) / (a * a).sum())
    t = target.mean(axis=0) - scale * source.mean(axis=0) @ r
    return r, scale, t


def fit():
    reg = read(HERE / "construction.json")
    marks = read(HERE / "geographic-marks.json")["observations"]
    _, ids, xyz, good = load_split()
    construction = xyz[good & (ids % 5 != 0)]
    w0 = np.array(reg["world_origin"])
    basis = np.array(reg["world_axes"])
    world = local_xyz(construction, reg) @ basis + w0
    valid = (world[:, 1] > 76) & (world[:, 1] < 88)
    world = world[valid]
    tree = cKDTree(world[:, [0, 2]])
    groundfile = (
        Path(".cache/worldblox/survey/derived")
        / _fingerprint(Grid())
        / SOURCE
        / "raster.npz"
    )
    with np.load(groundfile) as data:
        elevation = data["ground"]

    def position(chip):
        return w0 + (chip[0] - 460) * 0.05 * basis[0] + (chip[1] - 60) * 0.05 * basis[2]

    src = []
    dst = []
    detail = []
    for mark in marks:
        p = position(mark["source"])
        q = position(mark["city"])
        ix = tree.query_ball_point(p[[0, 2]], r=0.45)
        if len(ix) < 4:
            raise ValueError("Insufficient 3D points at " + mark["name"])
        p[1] = np.median(world[ix, 1])
        x, z = np.floor(q[[0, 2]] + HALO).astype(int)
        cells = elevation[z - 1 : z + 2, x - 1 : x + 2]
        if np.isfinite(cells).sum() < 3:
            raise ValueError("No primary ground at " + mark["name"])
        q[1] = np.nanmedian(cells)
        src.append(p)
        dst.append(q)
        detail.append(
            dict(
                mark,
                local_3d_neighbours=len(ix),
                neighbour_height_iqr_m=float(
                    np.percentile(world[ix, 1], 75) - np.percentile(world[ix, 1], 25)
                ),
                ground_sites=int(np.isfinite(cells).sum()),
                original_world=p.tolist(),
                target=q.tolist(),
            )
        )
    src = np.array(src)
    dst = np.array(dst)
    r, s, t = similarity(src, dst)
    for i, m in enumerate(detail):
        keep = np.arange(len(marks)) != i
        lr, ls, lt = similarity(src[keep], dst[keep])
        m["residual_m"] = float(np.linalg.norm(s * src[i] @ r + t - dst[i]))
        m["leave_one_out_m"] = float(np.linalg.norm(ls * src[i] @ lr + lt - dst[i]))
    origin = np.asarray(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    exports = {}
    for entry in ("native-relief", "support-flat", "map-flat"):
        mesh = trimesh.load(ROOT / (entry + ".glb"), force="scene").to_geometry()
        mesh.vertices = s * (mesh.vertices + origin) @ r + t - origin
        path = ROOT / (entry + "-anchored.glb")
        mesh.export(path)
        exports[entry] = digest(path)
    result = {
        "previous": digest(HERE / "construction.json"),
        "marks": detail,
        "source_to_initial_world_scale": reg["metric_scale"],
        "world_refit_rotation": r.tolist(),
        "world_refit_scale": s,
        "world_refit_translation": t.tolist(),
        "corrected_meters_per_local_unit": s * reg["metric_scale"],
        "exports": exports,
        "control_3d_span_m": float(
            np.linalg.norm(dst[:, None, :] - dst[None, :, :], axis=2).max()
        ),
        "source_aerial_sha256": digest(ROOT / "ortho2020.tif"),
    }
    write(HERE / "geographic-fit.json", result)
    print(s, [(m["name"], round(m["leave_one_out_m"], 2)) for m in detail])


if __name__ == "__main__":
    fit()
