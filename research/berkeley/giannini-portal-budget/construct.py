"""Fit a central three-bay portal from source-only geometry and a declared anchor-point budget."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-portal-budget")
sys.path.insert(0, str(HERE.parent / "giannini-portal"))
from fit import NAMES, append_part, camera, polygon_surface, rect_corners, w06


def in_poly(xy, poly):
    return shapely.contains_xy(poly, xy[:, 0], xy[:, 1])


def corners(ray, eye, uv, ctr, normal):
    d = ray(uv)
    denom = d @ normal
    t = ((ctr - eye) @ normal) / denom
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Unprojectable marked region")
    return eye + d * t[:, None]


def ordered_bounds(a):
    return np.array(
        [
            a[[0, 3], 0].mean(),
            a[[1, 2], 0].mean(),
            a[[2, 3], 1].mean(),
            a[[0, 1], 1].mean(),
        ]
    )


def samples(rec, reg, cam):
    _, ids, xyz, good = w06.load_split()
    q = w06.local_xyz(xyz[good & (ids % 5 != 0)], reg)
    ids = ids[good & (ids % 5 != 0)]
    yes = w06.eligibility(q, reg)
    q = q[yes]
    ids = ids[yes]
    im = rec.find_image_with_name("frame_00230.jpeg")
    visible = {int(p.point3D_id) for p in im.points2D if p.has_point3D()}
    vp = np.array([i in visible for i in ids])
    # One vote per 10 cm physical voxel, preferring a track directly observed in the anchor.
    order = np.argsort(~vp, kind="stable")
    _, pick = np.unique(
        np.floor(q[order] / 0.10).astype(int), axis=0, return_index=True
    )
    pick = order[pick]
    q = q[pick]
    return q, cam[2](q), vp[pick]


def proposals(outer):
    raw = w06.read(HERE.parent / "giannini-openings/construction-proposals.json")["230"]
    selected = []
    polygon = Polygon(outer)
    for item in raw["boxes"]:
        a, b, c, d = np.array(item["box"]) * np.tile(
            [1050 / raw["size"][0], 698 / raw["size"][1]], 2
        )
        xy = np.array([[a, b], [c, b], [c, d], [a, d]])
        if in_poly(xy.mean(0)[None, :], polygon)[0]:
            selected.append((item["kind"], item["score"], xy))
    doors = sorted((s for s in selected if s[0] == "door"), key=lambda v: -v[1])
    if not doors:
        raise ValueError("No central source door")
    door = doors[0][2]
    cx = door[:, 0].mean()
    result = {"door": door}
    for name, sign in [("left_window", -1), ("right_window", 1)]:
        group = [
            v
            for v in selected
            if v[0] == "window" and sign * (v[2][:, 0].mean() - cx) > 0
        ]
        if group:
            result[name] = min(group, key=lambda v: abs(v[2][:, 0].mean() - cx))[2]
    return result


def front(q, uv, vis, outer, mouths):
    ok = in_poly(uv, Polygon(outer))
    for b in mouths.values():
        ok &= ~in_poly(uv, Polygon(b).buffer(3))
    p, n, xy = q[ok], vis[ok], uv[ok]
    rng = np.random.default_rng(1309)
    cand = []
    required = np.ptp(outer, axis=0) * [0.42, 0.36]
    for _ in range(550):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        v = np.cross(b - a, c - a)
        size = np.linalg.norm(v)
        if size < 1e-8:
            continue
        v /= size
        if abs(v[2]) < np.cos(np.deg2rad(20)):
            continue
        hit = abs((p - a) @ v) <= 0.07
        if hit.sum() < 20 or np.any(np.ptp(xy[hit], axis=0) < required):
            continue
        weight = int(hit.sum() + n[hit].sum())
        cand.append((weight, float(np.median(p[hit, 2])), hit))
    if not cand:
        raise ValueError("Unsupported front plane")
    best = max(a[0] for a in cand)
    # Nearer surfaces are eligible only if nearly as well supported as the dominant plane.
    _, _, hit = max(
        (x for x in cand if x[0] >= 0.85 * best), key=lambda x: (x[1], x[0])
    )
    center = p[hit].mean(0)
    normal = np.linalg.svd(p[hit] - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    if normal[2] < np.cos(np.deg2rad(20)):
        raise ValueError("Unreliable front orientation")
    return (
        center,
        normal,
        {
            "n": int(hit.sum()),
            "direct_anchor_n": int(n[hit].sum()),
            "rms_m": float(np.sqrt(np.mean(((p[hit] - center) @ normal) ** 2))),
        },
    )


def depth_inside(q, uv, d, vis, poly, anchors, mode):
    region = Polygon(poly)
    if mode == "B":
        region = shapely.affinity.scale(region, xfact=0.88, yfact=0.88, origin="center")
    inside = in_poly(uv, region) & (d < -0.08) & (d >= -3)
    vals = d[inside]
    pixels = uv[inside]
    v = vis[inside]
    if len(vals) < 8:
        return None, {"n": len(vals), "reason": "insufficient recessed returns"}
    span = np.maximum(np.ptp(poly, axis=0), 1)
    w = 1.0 + v.astype(float)
    if anchors is not None:
        dif = (pixels[:, None, :] - np.array(anchors)[None, :, :]) / span
        w *= 1 + 2 * np.exp(-np.min((dif * dif).sum(2), axis=1) / (0.2**2))
    grid = np.arange(-3, -0.079, 0.02)
    candidates = []
    for z in grid:
        take = abs(vals - z) <= 0.09
        if take.sum() < 8 or np.any(np.ptp(pixels[take], axis=0) < 0.25 * span):
            continue
        candidates.append(
            (np.sum(w[take] * np.maximum(0, 1 - abs(vals[take] - z) / 0.11)), take)
        )
    if not candidates:
        return None, {"n": len(vals), "reason": "recess lacks spatial coverage"}
    _, keep = max(candidates, key=lambda x: x[0])
    depth = float(np.median(vals[keep]))
    return depth, {
        "n": int(keep.sum()),
        "total_behind": len(vals),
        "direct_anchor_n": int(v[keep].sum()),
        "range_depth_p10_p90_m": np.quantile(vals[keep], [0.1, 0.9]).tolist(),
    }


def adjust(bounds, mapped, depth):
    # Axis-aligned rectangle in the measured facade plane. Normalize four independent
    # edge classifiers to compare recessed interior to masonry exterior at each side.
    a, b, c, d = bounds
    span = np.array([b - a, d - c])
    updated = bounds.copy()
    recess = depth < -0.15
    front = abs(depth) < 0.10
    for i, (axis, edge, sign) in enumerate(
        [(0, a, 1), (0, b, -1), (1, c, 1), (1, d, -1)]
    ):
        oth = 1 - axis
        lo = (c, a)[axis]
        hi = (d, b)[axis]
        aligned = (mapped[:, oth] >= lo + 0.1 * span[oth]) & (
            mapped[:, oth] <= hi - 0.1 * span[oth]
        )
        scale = span[axis]
        radius = 0.23 * scale
        candidates = []
        max_delta = (0.4, 0.28)[axis]
        for delta in np.linspace(-max_delta, max_delta, 33):
            fl = edge + delta * scale
            signed = sign * (mapped[:, axis] - fl)
            inp = aligned & (signed >= 0) & (signed < radius) & (recess | front)
            out = aligned & (signed < 0) & (signed > -radius) & (recess | front)
            if min(inp.sum(), out.sum()) < 3:
                continue
            score = 0.5 * (recess[inp].mean() + front[out].mean()) - 0.3 * abs(delta)
            candidates.append((score, -abs(delta), fl))
        if candidates:
            updated[i] = max(candidates)[2]
    return updated


def make(mode):
    start = perf_counter()
    reg = w06.read(w06.HERE / "construction.json")
    rec, *_ = w06.load_split()
    cam = camera(rec, reg, 230)
    eye, ray, _, _ = cam
    marks = w06.read(HERE / ("anchor.json" if mode == "A" else "outer.json"))
    outer = np.array(marks["wall"])
    mouths = {n: np.array(marks[n]) for n in NAMES} if mode == "A" else proposals(outer)
    q, uv, vis = samples(rec, reg, cam)
    center, n, info = front(q, uv, vis, outer, mouths)
    obs = corners(ray, eye, outer, center, n)
    right = w06.unit(obs[2] - obs[3])
    up = w06.unit(np.cross(n, right))
    if up[1] < 0:
        up = -up
    axes = np.array([right, up, n])
    pane = lambda p: (p - center) @ axes.T
    local = lambda p: p @ axes + center
    tofront = lambda p: pane(corners(ray, eye, p, center, n))
    front_uv = tofront(outer)
    e0, e1, low, _ = ordered_bounds(front_uv)
    wall_corner = local(
        np.c_[
            [[e0, front_uv[0, 1]], [e1, front_uv[1, 1]], [e1, low], [e0, low]],
            np.zeros(4),
        ]
    )
    if mode == "A":
        crest = tofront(marks["crest_l"])[:, :2]
        notch = tofront(marks["notch"])[:, :2]
        crest_r = tofront(marks["crest_r"])[:, :2]
        t = np.linspace(0, 1, 20)[:, None]
        bez = (
            (1 - t) ** 2 * notch[0]
            + 2 * t * (1 - t) * (2 * notch[1] - 0.5 * (notch[0] + notch[2]))
            + t * t * notch[2]
        )
        crown = [*crest, *bez, *crest_r]
    else:
        crown = []
    out_ring = np.array(
        [[e0, low], [e0, front_uv[0, 1]], *crown, [e1, front_uv[1, 1]], [e1, low]]
    )
    outer_poly = Polygon(out_ring)
    bbs = {}
    models = {}
    parts = trimesh.Scene()
    depth = (q - center) @ n
    source_uv = tofront(uv)[:, :2]
    notes = {}
    for name, poly in mouths.items():
        bb = ordered_bounds(tofront(poly))
        bb = adjust(bb, source_uv, depth) if mode == "B" else bb
        bbs[name] = bb
        f = rect_corners(bb)
        front_q = local(np.c_[f, np.zeros(4)])
        prefix = {"left_window": "left", "door": "door", "right_window": "right"}[name]
        side = "r" if name == "right_window" else "l"
        anchors = (
            [marks[prefix + "_rear_t" + side], marks[prefix + "_rear_b" + side]]
            if mode == "A"
            else None
        )
        dep, notes[name] = depth_inside(q, uv, depth, vis, poly, anchors, mode)
        models[name] = {"mouth": front_q.tolist(), "rear": None, "recess_m": None}
        if dep is None:
            continue
        if mode == "A":
            top, bot = pane(corners(ray, eye, anchors, center + dep * n, n))
            rb = bb.copy()
            rb[1 if side == "r" else 0] = (top[0] + bot[0]) / 2
            rb[2:] = [bot[1], top[1]]
        else:
            rb = ordered_bounds(pane(corners(ray, eye, poly, center + dep * n, n)))
            # Rectification can widen a rear box in an oblique image. The back is
            # allowed to meet the mouth at a splayed reveal; its size remains measured.
        if rb[0] >= rb[1] or rb[2] >= rb[3]:
            continue
        bface = rect_corners(rb)
        back = local(np.c_[bface, np.full(4, dep)])
        wall = np.concatenate([front_q, back])
        fs = []
        for i in range(4):
            j = (i + 1) % 4
            fs += [[i, j, i + 4], [j, j + 4, i + 4]]
        append_part(parts, name + "-reveals", wall, fs, "stone")
        v, fcs = polygon_surface(Polygon(bface), dep)
        append_part(
            parts, name + "-back", local(v), fcs, "door" if name == "door" else "glass"
        )
        models[name].update(rear=back.tolist(), recess_m=-dep)
    if not outer_poly.is_valid:
        raise ValueError("Invalid measured silhouette")
    frontpoly = outer_poly.difference(
        shapely.union_all([Polygon(rect_corners(bb)) for bb in bbs.values()])
    )
    v, f = polygon_surface(frontpoly, 0)
    append_part(parts, "stone-front", local(v), f, "stone")
    out = OUT / mode
    out.mkdir(parents=True, exist_ok=True)
    base = np.array(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    fit = w06.read(w06.HERE / "toe-fit.json")
    exports = {}
    for key in ("w06", "studio"):
        scene = parts.copy()
        for part in scene.geometry.values():
            world = part.vertices @ np.asarray(reg["world_axes"]) + reg["world_origin"]
            if key == "studio":
                world = (
                    fit["world_refit_scale"] * world @ fit["world_refit_rotation"]
                    + fit["world_refit_translation"]
                )
            part.vertices = world - base
        file = out / f"giannini-portal-{key}.glb"
        scene.export(file)
        reopen = trimesh.load(file, force="scene", process=False)
        for k, m in scene.geometry.items():
            np.testing.assert_array_equal(
                m.triangles.astype("float32"), reopen.geometry[k].triangles
            )
        exports[key] = w06.digest(file)
    return {
        "mode": mode,
        "training_track_voxels": len(q),
        "anchor_marks": 32 if mode == "A" else 4,
        "front_support": info,
        "back_support": notes,
        "openings": models,
        "wall_rect_corners_local": wall_corner.tolist(),
        "exports": exports,
        "parts": {k: len(m.faces) for k, m in parts.geometry.items()},
        "dependency_marks_sha256": w06.digest(
            HERE / ("anchor.json" if mode == "A" else "outer.json")
        ),
        "runtime_s": perf_counter() - start,
    }


if __name__ == "__main__":
    for mode in ("A", "B"):
        rec = make(mode)
        w06.write(HERE / (mode + "-construction.json"), rec)
        print(
            mode,
            rec["front_support"],
            [
                (n, m["recess_m"], rec["back_support"][n])
                for n, m in rec["openings"].items()
            ],
            rec["parts"],
            flush=True,
        )
