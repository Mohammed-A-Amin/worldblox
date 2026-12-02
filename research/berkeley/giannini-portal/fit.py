"""Fit marked architectural boundaries and measured rear planes to three real views."""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely
import trimesh
from scipy.signal import find_peaks
from shapely.geometry import Polygon
from trimesh.visual.material import PBRMaterial

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-portal")
sys.path.insert(0, str(HERE.parent / "giannini-views"))
import reconstruct as w06

NAMES = ("left_window", "door", "right_window")
PALETTE = {
    "stone": (184, 174, 151, 255),
    "door": (78, 91, 81, 255),
    "glass": (83, 102, 107, 255),
    "metal": (117, 130, 124, 255),
}
CONTROL_SHA = "d7fb076ffe0dac8bbae19963e9620d1fe45539709c07e06b1d6cf135a5e5cf33"


def camera(rec, reg, n):
    image = rec.find_image_with_name(f"frame_{n:05d}.jpeg")
    cam = rec.cameras[image.camera_id]
    R = image.cam_from_world().matrix()
    centre = w06.local_xyz(image.projection_center(), reg)
    basis = np.asarray(reg["local_axes"])
    scale = np.array([cam.width / 1050, cam.height / 698])

    def ray(xy):
        raw = cam.cam_ray_from_img(np.atleast_2d(xy) * scale) @ R[:, :3]
        return raw @ basis.T

    def pixels(q):
        raw = q @ basis / reg["metric_scale"] + reg["point_origin"]
        return cam.img_from_cam(raw @ R[:, :3].T + R[:, 3]) / scale

    path = w06.ROOT / ("images" if n == 230 else "images_2") / image.name
    return centre, ray, pixels, path


def triangulate(rays):
    eye = np.asarray([p[0] for p in rays])
    vec = np.asarray([w06.unit(p[1]) for p in rays])
    proj = np.eye(3) - vec[:, :, None] * vec[:, None, :]
    pt = np.linalg.solve(proj.sum(axis=0), np.einsum("nij,nj->i", proj, eye))
    return pt, np.linalg.norm(np.cross(pt - eye, vec), axis=1)


def controls(markings, cameras):
    by_key = {}
    count = {}
    for frame, mark in markings.items():
        if not frame.isdigit():
            continue
        centre, ray, _, _ = cameras[int(frame)]
        count[frame] = 0
        for name, val in mark.items():
            ring = name in (*NAMES, "wall", "crest_l", "crest_r", "notch")
            for i, xy in enumerate(val if ring else [val]):
                if xy is None:
                    continue
                key = f"{name}:{i}" if ring else name
                by_key.setdefault(key, []).append((centre, ray(xy)[0]))
                count[frame] += 1
    return by_key, count


def rect_corners(bounds):
    x0, x1, y0, y1 = bounds
    return np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]])


def append_part(scene, key, verts, faces, role):
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-8))
    mesh.remove_unreferenced_vertices()
    mat = PBRMaterial(
        name=role,
        baseColorFactor=PALETTE[role],
        metallicFactor=0.0,
        roughnessFactor=0.85,
        doubleSided=True,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    scene.add_geometry(mesh, node_name=key, geom_name=key)


def polygon_surface(poly, z):
    vs = []
    fs = []
    for t in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
        coords = np.array(t.exterior.coords)[:3]
        if np.linalg.det(coords[1:] - coords[0]) < 0:
            coords = coords[::-1]
        start = len(vs)
        vs.extend(np.c_[coords, np.full(3, z)])
        fs.append([start, start + 1, start + 2])
    return np.asarray(vs), np.asarray(fs)


def profile_metal(cams, to_local, rear, z):
    """Only emit coplanar metal bands with a repeated bright line in multiple real views."""
    x0, x1, y0, y1 = rear
    us = np.linspace(x0, x1, max(16, int((x1 - x0) / 0.01)))
    vs = np.linspace(y0, y1, max(16, int((y1 - y0) / 0.01)))
    xx, yy = np.meshgrid(us, vs)
    points = to_local(np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z))))
    images = []
    for _, _, pixels, path in cams.values():
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        uv = pixels(points) * [g.shape[1] / 1050, g.shape[0] / 698] - 0.5
        im = cv2.remap(
            g, uv.reshape(*xx.shape, 2).astype("float32"), None, cv2.INTER_LINEAR
        ).astype(float)
        images.append(im)
    bands = []
    for axis, coord in [(0, us), (1, vs)]:
        scores = []
        for img in images:
            v = img if axis == 0 else img.T
            # The surrounding +/-6 cm on both sides must be darker for a substantial visible span.
            v = v[int(0.1 * len(v)) : int(0.9 * len(v))]
            delta = np.minimum(v - np.roll(v, 6, axis=1), v - np.roll(v, -6, axis=1))
            scores.append(np.quantile(delta, 0.55, axis=0))
        score = np.median(
            scores, axis=0
        )  # at least two of three independent projections
        ix, _ = find_peaks(score, height=4.0, distance=12, prominence=3.0)
        for j in ix:
            if coord[j] - coord[0] < 0.12 or coord[-1] - coord[j] < 0.12:
                continue
            a = b = j
            while a > 0 and score[a - 1] >= score[j] * 0.5:
                a -= 1
            while b + 1 < len(score) and score[b + 1] >= score[j] * 0.5:
                b += 1
            if a == b or coord[b] - coord[a] > 0.12:
                continue
            bands.append(
                {
                    "axis": "vertical" if axis == 0 else "horizontal",
                    "edge0": float(coord[a]),
                    "edge1": float(coord[b]),
                    "center": float(coord[j]),
                    "median_contrast": float(score[j]),
                }
            )
    return bands


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    if w06.digest(HERE / "marks.json") != CONTROL_SHA:
        raise ValueError("Changed annotations")
    reg = w06.read(w06.HERE / "construction.json")
    fit = w06.read(w06.HERE / "toe-fit.json")
    rec, *_ = w06.load_split()
    cams = {n: camera(rec, reg, n) for n in [230, 193, 241]}
    marks, count = controls(w06.read(HERE / "marks.json"), cams)
    fit_points = {}
    residual = {}
    for k, obs in marks.items():
        if len(obs) >= 2:
            pt, errors = triangulate(obs)
            fit_points[k] = pt
            residual[k] = {
                "views": len(obs),
                "rms_perpendicular_m": float(np.sqrt(np.mean(errors**2))),
            }
    points = np.array(
        [fit_points[f"{k}:{i}"] for k in NAMES + ("wall",) for i in range(4)]
    )
    cen = np.median(points, axis=0)
    normal = np.linalg.svd(points - cen)[2][-1]
    dif = (points - cen) @ normal
    good = abs(dif - np.median(dif)) <= max(
        0.15, 3 * np.median(abs(dif - np.median(dif)))
    )
    cen = points[good].mean(axis=0)
    normal = np.linalg.svd(points[good] - cen)[2][-1]
    if normal @ (cams[230][0] - cen) < 0:
        normal = -normal
    right = w06.unit(fit_points["wall:2"] - fit_points["wall:3"])
    right = w06.unit(right - normal * (right @ normal))
    up = w06.unit(np.cross(normal, right))
    if up @ [0.0, 1.0, 0.0] < 0:
        up = -up
    axes = np.array([right, up, normal])
    pane = lambda p: (p - cen) @ axes.T
    to_local = lambda p: p @ axes + cen

    def pt(key):
        if key in fit_points:
            return pane(fit_points[key])
        eye, v = marks[key][0]
        return pane(eye + v * (np.dot(cen - eye, normal) / np.dot(v, normal)))

    def box(name):
        a = np.array([pt(f"{name}:{i}") for i in range(4)])
        return np.array(
            [
                a[[0, 3], 0].mean(),
                a[[1, 2], 0].mean(),
                a[[2, 3], 1].mean(),
                a[[0, 1], 1].mean(),
            ]
        )

    bounds = {name: box(name) for name in NAMES}
    e0, e1, low, _ = box("wall")
    crest = [pt(f"crest_l:{i}")[:2] for i in range(4)]
    notch = np.array([pt(f"notch:{i}")[:2] for i in range(3)])
    t = np.linspace(0, 1, 20)
    bezier = (
        ((1 - t) ** 2)[:, None] * notch[0]
        + (2 * t * (1 - t))[:, None] * (2 * notch[1] - (notch[0] + notch[2]) / 2)
        + (t**2)[:, None] * notch[2]
    )
    crown = crest + list(bezier) + [pt(f"crest_r:{i}")[:2] for i in range(3)]
    outer = np.array(
        [[e0, low], [e0, pt("wall:0")[1]], *crown, [e1, pt("wall:1")[1]], [e1, low]]
    )
    poly = Polygon(outer)
    if not poly.is_valid:
        raise ValueError("Unresolved proscenium silhouette")
    polys = {k: Polygon(rect_corners(b)) for k, b in bounds.items()}
    surface = poly.difference(shapely.union_all(list(polys.values())))
    scene = trimesh.Scene()
    front_verts, front_faces = polygon_surface(surface, 0.0)
    append_part(scene, "stone-front", to_local(front_verts), front_faces, "stone")
    models = {}
    for name in NAMES:
        pref = {"left_window": "left", "right_window": "right", "door": "door"}[name]
        side = "r" if pref == "right" else "l"
        top = pt(pref + "_rear_t" + side)
        bottom = pt(pref + "_rear_b" + side)
        depth = float(np.mean([top[2], bottom[2]]))
        if depth >= -0.015:
            raise ValueError(f"{name} has no supported recessed backing")
        rb = bounds[name].copy()
        rb[1 if side == "r" else 0] = (top[0] + bottom[0]) / 2
        rb[2:] = [bottom[1], top[1]]
        front = rect_corners(bounds[name])
        back = rect_corners(rb)
        wall = np.concatenate(
            (np.c_[front, np.zeros(4)], np.c_[back, np.full(4, depth)])
        )
        fs = []
        for i in range(4):
            j = (i + 1) % 4
            fs.extend([[i, j, i + 4], [j, j + 4, i + 4]])
        append_part(scene, name + "-reveals", to_local(wall), fs, "stone")
        bands = profile_metal(cams, to_local, rb, depth)
        rpoly = Polygon(back)
        strips = []
        for band in bands:
            x0, x1, y0, y1 = rb
            if band["axis"] == "horizontal":
                strips.append(shapely.box(x0, band["edge0"], x1, band["edge1"]))
            else:
                strips.append(shapely.box(band["edge0"], y0, band["edge1"], y1))
        trim = shapely.union_all(strips)
        v, f = polygon_surface(rpoly.difference(trim), depth)
        append_part(
            scene, name + "-back", to_local(v), f, "door" if name == "door" else "glass"
        )
        if not trim.is_empty:
            v, f = polygon_surface(trim, depth)
            append_part(scene, name + "-observed-frame-lines", to_local(v), f, "metal")
        models[name] = {
            "mouth": to_local(wall[:4]).tolist(),
            "rear": to_local(wall[4:]).tolist(),
            "recess_m": -depth,
            "independent_back_corner_depth_disagreement_m": float(
                abs(top[2] - bottom[2])
            ),
            "observed_bands": bands,
            "single_unmeasured_rear_edge_copied_from_front": (
                "left" if side == "r" else "right"
            ),
        }
    origin = np.array(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    ax = np.array(reg["world_axes"])
    results = {}
    parts = {}
    for key in ["w06", "studio"]:
        moved = scene.copy()
        for name, m in moved.geometry.items():
            world = m.vertices @ ax + reg["world_origin"]
            if key == "studio":
                world = (
                    fit["world_refit_scale"] * world @ fit["world_refit_rotation"]
                    + fit["world_refit_translation"]
                )
            m.vertices = world - origin
            parts[name] = len(m.faces)
        dest = OUT / f"giannini-portal-{key}.glb"
        moved.export(dest)
        reopen = trimesh.load(dest, force="scene", process=False)
        for name, m in moved.geometry.items():
            np.testing.assert_array_equal(
                reopen.geometry[name].triangles, m.triangles.astype("float32")
            )
            if len(m.faces) >= 20000:
                raise ValueError("Studio mesh exceeds requested threshold")
        results[key] = w06.digest(dest)
    ctr_local = to_local(
        np.c_[
            [[e0, pt("wall:0")[1]], [e1, pt("wall:1")[1]], [e1, low], [e0, low]],
            np.zeros(4),
        ]
    )
    receipt = {
        "exports": results,
        "marks_sha256": CONTROL_SHA,
        "protocol_sha256": w06.digest(HERE / "PLAN.md"),
        "source_sha256": {str(i): w06.digest(cam[3]) for i, cam in cams.items()},
        "source_image_marks": count,
        "point_errors": residual,
        "front_inliers": int(good.sum()),
        "front_controls": len(points),
        "front_plane_rms_m": float(
            np.sqrt(np.mean(((points[good] - cen) @ normal) ** 2))
        ),
        "front_centroid_local": cen.tolist(),
        "front_axes_local": axes.tolist(),
        "wall_rect_corners_local": ctr_local.tolist(),
        "front_outer_poly_uv": outer.tolist(),
        "openings": models,
        "part_triangles": parts,
        "triangles": sum(parts.values()),
        "toe_fit_sha256": w06.digest(w06.HERE / "toe-fit.json"),
        "runtime_seconds": perf_counter() - t0,
    }
    w06.write(HERE / "construction.json", receipt)
    print(
        count,
        parts,
        {k: round(v["recess_m"], 3) for k, v in models.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
