"""Anchor a calibrated entrance to map/survey controls and export the physically observed relief."""

import json
from pathlib import Path

import numpy as np
import pycolmap
import trimesh
from fetch import ROOT, digest, fetch
from scipy.spatial import Delaunay

from worldblox.grid import Grid
from worldblox.survey import HALO, _fingerprint

HERE = Path(__file__).resolve().parent
CAMPUS = Path("build/berkeley-walking-survey-v4")
EDGES = Path("build/wall-observability/edges.json")
KEY = "w24025042-e0006"
SOURCE = "CA_AlamedaCo_3_2021"
FRAME = "frame_00230.jpeg"


def unit(vec):
    return vec / np.linalg.norm(vec)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_split():
    fetch()
    rec = pycolmap.Reconstruction(ROOT / "colmap/sparse/0")
    points = rec.points3D
    ids = np.array(sorted(points), dtype=np.int64)
    xyz = np.array([points[int(key)].xyz for key in ids])
    good = np.array(
        [
            points[int(key)].track.length() >= 3 and points[int(key)].error <= 1.5
            for key in ids
        ]
    )
    return rec, ids, xyz, good


def fit_wall(q, direction):
    if len(q) < 15:
        raise ValueError("Exterior facade plane lacks multi-view support")
    rng = np.random.default_rng(2026)
    best = np.zeros(len(q), dtype=bool)
    for _ in range(1500):
        a, b, c = q[rng.choice(len(q), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-8:
            continue
        normal = unit(normal)
        if abs(normal @ direction) < 0.94:
            continue
        keep = np.abs((q - a) @ normal) < 0.025
        if keep.sum() > best.sum():
            best = keep
    if best.sum() < 15:
        raise ValueError("Exterior facade plane lacks multi-view support")
    selected = q[best]
    normal = np.linalg.svd(selected - selected.mean(axis=0))[2][-1]
    if normal @ direction < 0:
        normal = -normal
    return selected.mean(axis=0), normal, int(best.sum())


def anchor(rec, ids, xyz, good):
    im = rec.find_image_with_name(FRAME)
    cam = rec.cameras[im.camera_id]
    rot = im.cam_from_world().matrix()[:, :3]
    eye = im.projection_center()
    ratio = np.array([cam.width / 1100, cam.height / 731])

    def rays(p):
        return cam.cam_ray_from_img(np.asarray(p) * ratio) @ rot

    observations = [s for s in im.points2D if s.has_point3D()]
    si = np.searchsorted(ids, [s.point3D_id for s in observations])
    selected = good[si] & (ids[si] % 5 != 0)
    xy = np.array([p.xy for p in observations])[selected] / ratio
    q = xyz[si[selected]]
    # Upper/lateral masonry strips avoid the portico's nearer rectangular piers.
    strips = [
        (700, 103, 834, 140),
        (775, 150, 845, 207),
        (805, 212, 849, 312),
        (231, 206, 256, 303),
        (263, 169, 291, 205),
        (269, 148, 282, 166),
    ]
    mask = np.zeros(len(q), bool)
    for x0, y0, x1, y1 in strips:
        mask |= (
            (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        )
    plane, normal, n = fit_wall(q[mask], -rot[2])
    corners = rays([[250, 95], [852, 69]])
    corners = eye + corners * ((plane - eye) @ normal / (corners @ normal))[:, None]
    side = unit(corners[1] - corners[0])
    up = unit(np.cross(normal, side))
    if up @ (-rot[1]) < 0:
        up = -up
    extent = np.linalg.norm(corners[1] - corners[0])
    basis = np.array([side, up, normal])
    origin = corners.mean(axis=0)
    edge = read(EDGES)["features"][KEY]
    axis = np.asarray(edge["axis"])
    out = np.asarray(edge["outward"])
    world_axes = np.array([[-axis[0], 0, -axis[1]], [0, 1, 0], [out[0], 0, out[1]]])
    span = edge["length_m"]
    scale = span / extent
    xy_origin = np.asarray(edge["start"]) + axis * span / 2
    world_origin = np.array([xy_origin[0], 0, xy_origin[1]])
    # Intersect the photo ray with locally observed pavement near the foot of the stairs.
    ground_xy = np.array([550, 550])
    near = np.linalg.norm(xy - ground_xy, axis=1) < 32
    ground = q[near]
    if len(ground) < 8:
        raise ValueError("Pavement control lacks 3D tracks")
    gheight = np.median((ground - origin) @ up)
    direction = rays([ground_xy])[0]
    ground_point = eye + direction * (gheight - (eye - origin) @ up) / (direction @ up)
    metric = (ground_point - origin) @ basis.T * scale
    ground_world = world_origin + metric @ world_axes
    ras = (
        Path(".cache/worldblox/survey/derived")
        / _fingerprint(Grid())
        / SOURCE
        / "raster.npz"
    )
    with np.load(ras) as data:
        x, z = np.floor(ground_world[[0, 2]] + HALO).astype(int)
        patch = data["ground"][z - 1 : z + 2, x - 1 : x + 2]
    if np.isfinite(patch).sum() < 3:
        raise ValueError("Missing primary pavement height")
    elev = float(np.nanmedian(patch))
    world_origin[1] = elev - metric[1]
    return {
        "point_origin": origin.tolist(),
        "local_axes": basis.tolist(),
        "metric_scale": float(scale),
        "height_axis": up.tolist(),
        "world_axes": world_axes.tolist(),
        "world_origin": world_origin.tolist(),
        "map_edge": KEY,
        "span_m": span,
        "pavement_m": elev,
        "pavement_east_south": ground_world[[0, 2]].tolist(),
        "construction_ground_sites": int(np.isfinite(patch).sum()),
        "pavement_tracks": len(ground),
        "masonry_plane_inliers": n,
        "masonry_eligible_tracks": int(mask.sum()),
        "pose_frame": FRAME,
        "source_ground_sha256": digest(ras),
    }


def local_xyz(xyz, params):
    return (
        (xyz - params["point_origin"])
        @ np.array(params["local_axes"]).T
        * params["metric_scale"]
    )


def eligibility(q, params):
    bottom = params["pavement_m"] - params["world_origin"][1]
    return (
        (abs(q[:, 0]) < params["span_m"] / 2)
        & (q[:, 1] >= bottom + 0.15)
        & (q[:, 1] < 0.1)
        & (q[:, 2] >= -3.0)
        & (q[:, 2] <= 3.0)
    )


def pool(q, step):
    if not len(q):
        return np.empty((0, 3))
    # Distinct source tracks may refer to the same textured edge. Each grid site votes once.
    cells = np.floor(q[:, :2] / step).astype(int)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    indices = np.argsort(inverse, kind="stable")
    groups = np.split(indices, np.flatnonzero(np.diff(inverse[indices])) + 1)
    return np.asarray([np.median(q[ix], axis=0) for ix in groups])


def geometry(q):
    verts = pool(q, 0.10)
    simp = Delaunay(verts[:, :2]).simplices
    tri = verts[simp]
    edges = tri - np.roll(tri, 1, axis=1)
    allowed = (np.linalg.norm(edges[:, :, :2], axis=2).max(axis=1) <= 0.65) & (
        abs(edges[:, :, 2]).max(axis=1) <= 0.40
    )
    return verts, simp[allowed]


def save_mesh(name, verts, faces, params):
    origin = np.array(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    position = (
        verts @ np.array(params["world_axes"])
        + np.array(params["world_origin"])
        - origin
    )
    mesh = trimesh.Trimesh(vertices=position, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    mesh.export(ROOT / (name + ".glb"))


def run():
    rec, ids, xyz, good = load_split()
    reg = anchor(rec, ids, xyz, good)
    q = local_xyz(xyz, reg)
    construction = q[(ids % 5 != 0) & good & eligibility(q, reg)]
    verts, faces = geometry(construction)
    flat = verts.copy()
    flat[:, 2] = np.median(construction[:, 2])
    save_mesh("native-relief", verts, faces, reg)
    save_mesh("support-flat", flat, faces, reg)
    half = reg["span_m"] / 2
    low = reg["pavement_m"] - reg["world_origin"][1] + 0.15
    rect = np.array([[-half, low, 0], [half, low, 0], [half, 0.1, 0], [-half, 0.1, 0]])
    save_mesh("map-flat", rect, [[0, 1, 2], [2, 3, 0]], reg)
    reg.update(
        {
            "source_points": len(xyz),
            "registered_views": len(rec.images),
            "source_eligible_tracks": len(construction),
            "source": {
                name: digest(ROOT / "colmap/sparse/0" / name)
                for name in ("points3D.bin", "images.bin", "cameras.bin")
            },
            "flat_depth_m": float(flat[0, 2]),
            "triangles": len(faces),
            "exports": {
                name: digest(ROOT / (name + ".glb"))
                for name in ("native-relief", "support-flat", "map-flat")
            },
        }
    )
    write(HERE / "construction.json", reg)
    print(
        {
            k: reg[k]
            for k in (
                "metric_scale",
                "span_m",
                "pavement_m",
                "pavement_east_south",
                "world_origin",
                "source_eligible_tracks",
                "triangles",
            )
        }
    )


if __name__ == "__main__":
    run()
