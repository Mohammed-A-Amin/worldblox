"""Re-triangulate source-only measurements with the published fisheye pose and calibration."""

from collections import defaultdict

import numpy as np
import pycolmap as cm

from views import DATA, TRAIN, name


def model():
    return cm.Reconstruction(DATA / "colmap/sparse/0")


def images(m, ids):
    by_name = {im.name: im for im in m.images.values()}
    return {i: by_name[name(i)] for i in ids}


def rays(im, uv):
    uv = np.atleast_2d(uv) * np.array([3008 / 1000, 2000 / 665])
    local = im.camera.cam_from_img(uv)
    return (
        np.column_stack([local, np.ones(len(uv))])
        @ im.cam_from_world().rotation.matrix()
    )


def project(im, xyz):
    local = im.cam_from_world() * np.atleast_2d(xyz)
    uv = im.camera.img_from_cam(local) * np.array([1000 / 3008, 665 / 2000])
    return uv, local[:, 2]


def triangulate(m, ids=TRAIN):
    cams = images(m, ids)
    groups = defaultdict(list)
    for i, im in cams.items():
        observations = [p for p in im.points2D if p.has_point3D()]
        uv = np.array([p.xy for p in observations]) * np.array(
            [1000 / 3008, 665 / 2000]
        )
        vectors = rays(im, uv)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        for p, xy, ray in zip(observations, uv, vectors):
            groups[p.point3D_id].append((i, xy, ray))
    out = []
    ids_out = []
    for key, records in groups.items():
        if len(records) < 2:
            continue
        rs = np.array([r for _, _, r in records])
        angles = np.arccos(np.clip(rs @ rs.T, -1, 1))
        if angles.max() < np.deg2rad(1):
            continue
        centers = np.array([cams[i].projection_center() for i, _, _ in records])
        proj = np.eye(3) - rs[:, :, None] * rs[:, None, :]
        xyz = np.linalg.lstsq(
            proj.sum(0), np.einsum("nij,nj->i", proj, centers), rcond=None
        )[0]
        if any(
            (q := project(cams[i], xyz))[1][0] <= 0 or np.linalg.norm(q[0][0] - xy) > 2
            for i, xy, _ in records
        ):
            continue
        out.append(xyz)
        ids_out.append(key)
    return np.array(out), ids_out


def corners(bounds):
    a, b, c, d = bounds
    return np.array([[a, b], [c, b], [c, d], [a, d]])


def lift(im, uv, center, normal):
    rr = rays(im, uv)
    C = im.projection_center()
    t = ((center - C) @ normal) / (rr @ normal)
    if np.any(t <= 0):
        return None
    return C + t[:, None] * rr


def bounds(uv):
    return np.r_[uv.min(0), uv.max(0)]


def similarity(a, b):
    l = np.maximum(a[:2], b[:2])
    h = np.minimum(a[2:], b[2:])
    inter = np.prod(np.maximum(0, h - l))
    return float(
        inter / max(1e-9, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)
    )
