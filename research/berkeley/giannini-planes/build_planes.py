"""Measure and bound construction-only planar pieces, protect aperture cones, and carve obstructed surface."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely
import trimesh
from scipy.spatial import Delaunay, QhullError, cKDTree
from shapely.geometry import Polygon, box

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-planes")
sys.path.insert(0, str(HERE.parent / "giannini-depth"))
from construct import transform, w06
from guard import first_premature, observed_rays
from worldblox.export import MAX_TRIANGLES, store_glb


def voxels(p):
    _, idx = np.unique(np.floor(p / 0.08).astype(int), axis=0, return_inverse=True)
    return np.stack(
        [np.bincount(idx, weights=v) / np.bincount(idx) for v in p.T], axis=1
    )


def local_normals(p):
    d, idx = cKDTree(p).query(p, k=12)
    points = p[idx]
    centered = points - points.mean(1)[:, None, :]
    eig, vec = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    n = vec[:, :, 0]
    axis = abs(n).argmax(1)
    ok = (
        (d[:, -1] <= 0.65)
        & (eig[:, 0] <= 0.4 * eig[:, 1])
        & (eig[:, 1] > 1e-9)
        & (abs(n).max(1) >= np.cos(np.deg2rad(25)))
    )
    return n, axis, ok


def fit_planes(points, normals, axis, family, rng):
    ids = np.flatnonzero(axis == family)
    models = []
    for _ in range(22):
        if len(ids) < 24:
            break
        p = points[ids]
        ns = normals[ids]
        best = None
        qual = (0, 0.0)
        for _ in range(650):
            a, b, c = p[rng.choice(len(p), 3, replace=False)]
            n = np.cross(b - a, c - a)
            size = np.linalg.norm(n)
            if size < 1e-8:
                continue
            n /= size
            if abs(n[family]) < np.cos(np.deg2rad(15)):
                continue
            dist = abs((p - a) @ n)
            keep = (dist <= 0.055) & (abs(ns @ n) >= np.cos(np.deg2rad(25)))
            count = int(keep.sum())
            if count < 24 or count < qual[0]:
                continue
            score = (count, -float(np.median(dist[keep])))
            if score > qual:
                best, qual = keep, score
        if best is None:
            break
        support = p[best]
        cen = support.mean(0)
        n = np.linalg.svd(support - cen, full_matrices=False)[2][-1]
        final = (abs((p - cen) @ n) <= 0.055) & (abs(ns @ n) >= np.cos(np.deg2rad(25)))
        ids = ids[~final]
        if final.sum() < 24:
            continue
        models.append((p[final], cen, n, family))
    return models


def surface_polygon(xy):
    try:
        t = Delaunay(xy).simplices
    except QhullError:
        return Polygon()
    q = xy[t]
    vec = q - np.roll(q, 1, axis=1)
    sides = np.linalg.norm(vec, axis=2)
    double = abs(vec[:, 0, 0] * vec[:, 1, 1] - vec[:, 0, 1] * vec[:, 1, 0])
    radius = np.prod(sides, axis=1) / (2 * np.maximum(double, 1e-10))
    ok = (sides.max(1) <= 1.75) & (radius <= 1) & (double >= 1e-8)
    if not ok.any():
        return Polygon()
    shape = shapely.union_all(shapely.polygons(q[ok]))
    shape = (
        shape.buffer(0.09, quad_segs=3, join_style="mitre", mitre_limit=2)
        .buffer(-0.09, quad_segs=3, join_style="mitre", mitre_limit=2)
        .simplify(0.08, preserve_topology=True)
    )
    return shapely.union_all([s for s in shapely.get_parts(shape) if s.area >= 0.25])


def cones(reg, rec):
    im = rec.find_image_with_name(w06.FRAME)
    cam = im.camera
    R = im.cam_from_world().rotation.matrix()
    orientation = np.array(reg["local_axes"])
    det = w06.read(HERE.parent / "giannini-openings/construction-proposals.json")["230"]
    eye = w06.local_xyz(im.projection_center(), reg)
    result = []
    for d in det["boxes"]:
        a, b, c, e = np.array(d["box"]) + [-2, -2, 2, 2]
        corners = np.array([[a, b], [c, b], [c, e], [a, e]])
        t = np.linspace(0, 1, 10, endpoint=False)[:, None]
        outline = np.concatenate(
            [p + (q - p) * t for p, q in zip(corners, np.roll(corners, -1, axis=0))]
        )
        normalized = cam.cam_from_img(
            outline * [cam.width / det["size"][0], cam.height / det["size"][1]]
        )
        hull = np.asarray(
            shapely.convex_hull(shapely.multipoints(normalized)).exterior.coords
        )[:-1]
        rays = np.c_[hull, np.ones(len(hull))] @ R @ orientation.T
        n = np.cross(rays, np.roll(rays, -1, axis=0))
        n /= np.linalg.norm(n, axis=1)[:, None]
        n *= np.where(n @ rays.mean(0) >= 0, 1.0, -1.0)[:, None]
        result.append(n)
    return eye, result


def clip_halfspace(poly, a, c):
    if not len(poly):
        return poly
    result = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        sp, sq = np.dot(p, a) + c, np.dot(q, a) + c
        if sp >= 0:
            result.append(p)
        if (sp >= 0) != (sq >= 0):
            result.append(p + (q - p) * sp / (sp - sq))
    return np.array(result)


def cut_openings(polygon, center, basis, eye, halfspaces):
    if polygon.is_empty:
        return polygon
    ring = np.array(box(*polygon.bounds).exterior.coords)[:-1]
    for sides in halfspaces:
        pts = ring
        for n in sides:
            pts = clip_halfspace(pts, basis @ n, (center - eye) @ n)
            if len(pts) < 3:
                break
        if len(pts) >= 3:
            polygon = polygon.difference(Polygon(pts))
    return polygon


def planar_triangles(poly):
    if poly.is_empty:
        return np.empty((0, 3, 2))
    tr = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    return np.array(
        [np.array(t.exterior.coords)[:3] for t in tr if t.area > 1e-10]
    ).reshape(-1, 3, 2)


def cells(poly):
    if poly.is_empty:
        return np.empty((0, 3, 2))
    lo = np.floor(np.array(poly.bounds[:2]) / 0.4).astype(int)
    hi = np.ceil(np.array(poly.bounds[2:]) / 0.4).astype(int)
    ys, xs = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]] * 0.4
    squares = shapely.box(xs.ravel(), ys.ravel(), xs.ravel() + 0.4, ys.ravel() + 0.4)
    faces = [
        planar_triangles(c)
        for c in shapely.intersection(squares, poly)
        if c.area > 1e-10
    ]
    return np.concatenate(faces) if faces else np.empty((0, 3, 2))


def lift(xy, center, basis):
    out = xy.copy()
    cc = out[:, 1] - out[:, 0]
    dd = out[:, 2] - out[:, 0]
    flip = cc[:, 0] * dd[:, 1] - cc[:, 1] * dd[:, 0] < 0
    out[flip] = out[flip][:, [0, 2, 1]]
    return out @ basis + center


def mesh(tris):
    items = np.asarray(tris).reshape(-1, 3, 3)
    return trimesh.Trimesh(
        vertices=items.reshape(-1, 3),
        faces=np.arange(items.size // 3).reshape(-1, 3),
        process=False,
    )


def compile_surface(reg, rec, pts):
    points = voxels(pts)
    normals, axes, ok = local_normals(points)
    rng = np.random.default_rng(1106)
    eye, apertures = cones(reg, rec)
    surfaces = []
    records = []
    family_names = ("side", "horizontal", "front")
    for f in range(3):
        models = fit_planes(points[ok], normals[ok], axes[ok], f, rng)
        for se, (support, center, n, family) in enumerate(models):
            if (eye - center) @ n < 0:
                n = -n
            u = np.eye(3)[(f + 1) % 3]
            u = u - u.dot(n) * n
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            basis = np.stack([u, v])
            xy = (support - center) @ basis.T
            poly = surface_polygon(xy)
            if poly.is_empty:
                continue
            kept = cut_openings(poly, center, basis, eye, apertures)
            tri = cells(kept)
            if not len(tri):
                continue
            key = f"{family_names[f]}-{se:02}"
            surfaces.append((key, center, basis, tri, lift(tri, center, basis)))
            records.append(
                {
                    "key": key,
                    "occupied_voxels": len(xy),
                    "center": center.tolist(),
                    "normal": n.tolist(),
                    "proposed_area_m2": kept.area,
                    "source_cones_removed_m2": poly.area - kept.area,
                    "rms_normal_m": float(
                        np.sqrt(np.mean(((support - center) @ n) ** 2))
                    ),
                }
            )
    return (
        surfaces,
        records,
        {
            "source_tracks": len(pts),
            "voxels": len(points),
            "eligible_normal_voxels": int(ok.sum()),
            "boxes_cut": len(apertures),
        },
    )


def carve(surfaces, reg):
    raw = np.concatenate([s[-1] for s in surfaces])
    axes, off = transform(reg)
    orig = trimesh.load(
        w06.ROOT / "native-relief.glb", force="scene", process=False
    ).to_geometry()
    orig = trimesh.Trimesh((orig.vertices - off) @ axes.T, orig.faces, process=False)
    o, d, length, nviews = observed_rays(reg)
    old_bad, _ = first_premature(orig, o, d, length)
    clear = np.ones(len(o), bool)
    clear[old_bad] = False
    active = np.flatnonzero(clear)
    alive = np.arange(len(raw))
    rounds = []
    while len(active) and len(alive):
        bad, faces = first_premature(
            mesh(raw[alive]), o[active], d[active], length[active]
        )
        if not len(bad):
            break
        ids = np.unique(faces)
        rounds.append({"rays": len(bad), "faces": len(ids)})
        alive = np.delete(alive, ids)
        active = active[bad]
    key = np.zeros(len(raw), bool)
    key[alive] = True
    print("guard", len(raw), len(alive), rounds, flush=True)
    return key, {
        "rays": len(o),
        "cameras": nviews,
        "baseline_clear": int(clear.sum()),
        "rounds": rounds,
    }


def exported(surfaces, live, reg, stem, geo=False):
    axes, off = transform(reg)
    scene = trimesh.Scene()
    offset = 0
    part_counts = {}
    fit = w06.read(w06.HERE / "toe-fit.json")
    origin = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    for key, center, basis, tris, xyz in surfaces:
        kept = tris[live[offset : offset + len(tris)]]
        offset += len(tris)
        if not len(kept):
            continue
        # Union on an agreed 1 μm precision grid reconstructs each planar outline after carving.
        cleaned = shapely.union_all(shapely.polygons(kept), grid_size=1e-6)
        rebuilt = planar_triangles(cleaned)
        if not len(rebuilt):
            continue
        vertices = lift(rebuilt, center, basis) @ axes + off
        if geo:
            vertices = (
                (vertices + origin)
                @ np.asarray(fit["world_refit_rotation"])
                * fit["world_refit_scale"]
                + fit["world_refit_translation"]
                - origin
            )
        for n, i in enumerate(range(0, len(vertices), MAX_TRIANGLES), 1):
            part = mesh(vertices[i : i + MAX_TRIANGLES])
            part.merge_vertices()
            part.visual.face_colors = [213, 203, 182, 255]
            group = f"{key}-{n}"
            scene.add_geometry(part, node_name=group, geom_name=group)
            part_counts[group] = len(part.faces)
    path = OUT / (stem + ".glb")
    sha = store_glb(scene, path)
    actual = trimesh.load(path, force="scene", process=False)
    for key, num in part_counts.items():
        assert len(actual.geometry[key].faces) == num <= MAX_TRIANGLES
    return {
        "path": str(path),
        "sha256": sha,
        "triangles": sum(part_counts.values()),
        "parts": part_counts,
    }


def main():
    start = perf_counter()
    reg = w06.read(w06.HERE / "construction.json")
    rec, ids, xyz, good = w06.load_split()
    pts = w06.local_xyz(xyz[good & (ids % 5 != 0)], reg)
    pts = pts[w06.eligibility(pts, reg)]
    surf, planes, diag = compile_surface(reg, rec, pts)
    print("planes", len(surf), diag, flush=True)
    live, guard = carve(surf, reg)
    off_tag = [
        ("planar-before-guard", np.ones(len(live), bool), False),
        ("planar", live, False),
        ("planar-studio", live, True),
    ]
    assets = {key: exported(surf, mask, reg, key, geo) for key, mask, geo in off_tag}
    w06.write(
        HERE / "construction.json",
        {
            "protocol": w06.digest(HERE / "protocol.md"),
            "W06": w06.digest(w06.HERE / "construction.json"),
            "construction_2D_boxes": w06.digest(
                HERE.parent / "giannini-openings/construction-proposals.json"
            ),
            "source": diag,
            "planes": planes,
            "guard": guard,
            "assets": assets,
            "seconds": perf_counter() - start,
        },
    )
    print([(k, a["triangles"], len(a["parts"])) for k, a in assets.items()], flush=True)


if __name__ == "__main__":
    main()
