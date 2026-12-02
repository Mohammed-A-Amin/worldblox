"""Fill only unsupported patches of a calibrated facade using two disjoint stereo pairs."""

import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "giannini-views"))
import reconstruct as w06

OUT = Path("build/giannini-depth")
STEP = 0.05
DEPTHS = np.linspace(-3, 3, 121, dtype=np.float32)
PROTOCOL = "7500d83daf8e8ccc82a0192a384a22112c25d1a73fd6a69b6cdfded8f3394713"


@dataclass
class View:
    name: str
    gray: np.ndarray
    camera: object
    rotation: np.ndarray
    translation: np.ndarray
    center: np.ndarray
    visible: set
    tree: cKDTree
    observed_depth: np.ndarray
    ratios: np.ndarray


def inputs(reg):
    rec, ids, xyz, good = w06.load_split()
    keep = (ids % 5 != 0) & good
    ids, xyz = ids[keep], xyz[keep]
    target = set(ids[w06.eligibility(w06.local_xyz(xyz, reg), reg)].tolist())
    allowed = set(ids.tolist())
    frames = []
    for path in sorted((w06.ROOT / "images_2").glob("frame_*.jpeg")):
        image = rec.find_image_with_name(path.name)
        cam = rec.cameras[image.camera_id]
        rgb = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        h, w = rgb.shape
        ratios = np.array([w / cam.width, h / cam.height])
        dt = image.cam_from_world().matrix()
        obs = [p for p in image.points2D if p.point3D_id in allowed]
        observed_ids = np.array([p.point3D_id for p in obs])
        observed_xy = np.asarray([p.xy for p in obs]) * ratios
        observed_xyz = xyz[np.searchsorted(ids, observed_ids)]
        seen_z = ((observed_xyz @ dt[2, :3]) + dt[2, 3]) * reg["metric_scale"]
        frames.append(
            View(
                path.name,
                rgb,
                cam,
                dt[:, :3],
                dt[:, 3],
                w06.local_xyz(image.projection_center(), reg),
                target.intersection(observed_ids),
                cKDTree(observed_xy),
                seen_z,
                ratios,
            )
        )
    return frames


def pair_selection(views, reg):
    middle = np.array(
        [0.0, (reg["pavement_m"] - reg["world_origin"][1] + 0.25) / 2, 0.0]
    )
    possibles = []
    for i, j in combinations(range(len(views)), 2):
        a, b = views[i], views[j]
        dot = w06.unit(a.center - middle) @ w06.unit(b.center - middle)
        angle = float(np.rad2deg(np.arccos(np.clip(dot, -1, 1))))
        common = len(a.visible & b.visible)
        if 5 <= angle <= 45 and common >= 40:
            possibles.append((common, i, j, angle))
    degree = np.zeros(len(views), int)
    pairs = []
    for common, i, j, angle in sorted(possibles, key=lambda p: (-p[0], p[1], p[2])):
        if degree[i] >= 3 or degree[j] >= 3:
            continue
        pairs.append((i, j, common, angle))
        degree[[i, j]] += 1
        if len(pairs) == 12:
            break
    return pairs


def projection(view, scene_xyz):
    camera_xyz = scene_xyz @ view.rotation.T + view.translation
    pixels = view.camera.img_from_cam(camera_xyz) * view.ratios
    return pixels, camera_xyz[:, 2]


def box(x):
    return cv2.boxFilter(
        np.asarray(x, np.float32), -1, (5, 5), borderType=cv2.BORDER_CONSTANT
    )


def sweep(views, pairs, xx, yy, reg):
    shape = xx.shape
    origin, axes = np.array(reg["point_origin"]), np.array(reg["local_axes"])
    xy = np.array([xx.ravel(), yy.ravel()]).T
    base = xy @ axes[:2] / reg["metric_scale"] + origin
    zaxis = axes[2] / reg["metric_scale"]
    selected = sorted({idx for i, j, _, _ in pairs for idx in (i, j)})
    vol = np.full((len(pairs), len(DEPTHS), *shape), -2, dtype=np.float16)
    for di, z in enumerate(DEPTHS):
        data = {}
        for i in selected:
            view = views[i]
            uv, front = projection(view, base + z * zaxis)
            uv = np.nan_to_num(uv, nan=-1e5).astype(np.float32)
            h, w = view.gray.shape
            valid = (
                (front > 0)
                & (uv[:, 0] >= 1)
                & (uv[:, 0] < w - 2)
                & (uv[:, 1] >= 1)
                & (uv[:, 1] < h - 2)
            ).reshape(shape)
            nearest = (
                uv.reshape(*shape, 2) - 0.5
            )  # COLMAP pixel centers start at (0.5, 0.5)
            g = cv2.remap(view.gray, nearest, None, cv2.INTER_LINEAR).astype(np.float32)
            mean = box(g)
            sd = np.sqrt(np.maximum(0.0, box(g * g) - mean * mean))
            data[i] = g, mean, sd, (sd >= 3.0) & (box(valid) > 0.9999)
        for pi, (i, j, _, _) in enumerate(pairs):
            a, ma, sa, va = data[i]
            b, mb, sb, vb = data[j]
            ncc = (box(a * b) - ma * mb) / np.maximum(1.0, sa * sb)
            vol[pi, di] = np.where(va & vb, np.clip(ncc, -1.0, 1.0), -2.0)
    winners = []
    counts = []
    for pi, (i, j, _, _) in enumerate(pairs):
        volume = vol[pi]
        best = volume.argmax(axis=0)
        score = np.take_along_axis(volume, best[None], axis=0)[0].astype(np.float32)
        distant = np.full(shape, -2.0, np.float32)
        for di in range(len(DEPTHS)):
            np.maximum(
                distant, np.where(abs(di - best) >= 5, volume[di], -2.0), out=distant
            )
        supported = (score >= 0.80) & ((score - distant) >= 0.04) & (distant > -1.99)
        count = int(supported.sum())
        index = np.flatnonzero(supported)
        points = base[index] + DEPTHS[best.ravel()[index], None] * zaxis
        verified = np.ones(len(index), bool)
        for k in (i, j):
            view = views[k]
            uv, front = projection(view, points)
            nearby = view.tree.query_ball_point(uv, 2.0)
            for n, neighbors in enumerate(nearby):
                if (
                    len(neighbors)
                    and (
                        abs(
                            view.observed_depth[neighbors]
                            - front[n] * reg["metric_scale"]
                        )
                        > 0.25
                    ).any()
                ):
                    verified[n] = False
        supported.ravel()[index[~verified]] = False
        counts.append(
            {"pass_ncc_unique": count, "after_source_depth_veto": int(supported.sum())}
        )
        winners.append((DEPTHS[best], np.where(supported, score, -2.0)))
    z_out = np.full(shape, np.nan)
    confidence = np.full(shape, -2.0)
    for ai, bi in combinations(range(len(pairs)), 2):
        if set(pairs[ai][:2]) & set(pairs[bi][:2]):
            continue
        za, sa = winners[ai]
        zb, sb = winners[bi]
        agreement = np.minimum(sa, sb)
        use = (agreement > confidence) & (abs(za - zb) <= 0.10001)
        z_out[use] = (za[use] + zb[use]) / 2
        confidence[use] = agreement[use]
    return z_out, counts


def triangles(xx, yy, depth):
    vertices = np.stack((xx, yy, depth), axis=-1)
    a, b, c, d = (
        vertices[:-1, :-1],
        vertices[:-1, 1:],
        vertices[1:, 1:],
        vertices[1:, :-1],
    )
    arr = np.concatenate(
        [
            np.stack([a, b, c], 2).reshape(-1, 3, 3),
            np.stack([a, c, d], 2).reshape(-1, 3, 3),
        ]
    )
    return arr[
        np.isfinite(arr).all(axis=(1, 2)) & (np.ptp(arr[:, :, 2], axis=1) <= 0.20001)
    ]


def gap_triangles(dense, sparse):
    """Clip new triangles to the complement of the original highest-priority source."""
    if not len(dense):
        return dense
    source = shapely.polygons(sparse[:, :, :2])
    region = shapely.union_all(source)
    shapely.prepare(region)
    patches = shapely.polygons(dense[:, :, :2])
    separate = shapely.disjoint(region, patches)
    partial = np.flatnonzero(~separate & ~shapely.covers(region, patches))
    tree = shapely.STRtree(source)
    pieces = list(dense[separate])
    for i in partial:
        nearby = tree.query(patches[i], predicate="intersects")
        remainder = shapely.difference(patches[i], shapely.union_all(source[nearby]))
        if remainder.area < 1e-9:
            continue
        face = dense[i]
        gradient = np.linalg.solve(face[1:, :2] - face[0, :2], face[1:, 2] - face[0, 2])
        for poly in shapely.get_parts(
            shapely.constrained_delaunay_triangles(remainder)
        ):
            if poly.area < 1e-9:
                continue
            xy = np.asarray(poly.exterior.coords)[:3]
            pieces.append(
                np.column_stack((xy, face[0, 2] + (xy - face[0, :2]) @ gradient))
            )
    return np.asarray(pieces).reshape(-1, 3, 3)


def transform(reg):
    origin = np.array(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    return np.array(reg["world_axes"]), np.array(reg["world_origin"]) - origin


def main():
    start = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    if w06.digest(HERE / "PLAN.md") != PROTOCOL:
        raise ValueError("Changed frozen protocol")
    reg = w06.read(w06.HERE / "construction.json")
    views = inputs(reg)
    pairs = pair_selection(views, reg)
    x = np.arange(-reg["span_m"] / 2 + STEP / 2, reg["span_m"] / 2, STEP)
    low = reg["pavement_m"] - reg["world_origin"][1] + 0.15
    y = np.arange(low + STEP / 2, 0.1, STEP)
    xx, yy = np.meshgrid(x, y)
    depth, counts = sweep(views, pairs, xx, yy, reg)
    proposed = triangles(xx, yy, depth)
    axs, off = transform(reg)
    baseline = w06.ROOT / "native-relief.glb"
    if w06.digest(baseline) != reg["exports"]["native-relief"]:
        raise ValueError("Changed W06 input")
    sparse = trimesh.load(baseline, force="scene").to_geometry()
    addition = gap_triangles(proposed, (sparse.triangles - off) @ axs.T)
    scene = trimesh.Scene()
    scene.add_geometry(sparse, geom_name="w06-sparse", node_name="w06-sparse")
    if len(addition):
        vertices, idx = np.unique(
            np.asarray(addition @ axs + off, np.float32).reshape(-1, 3),
            axis=0,
            return_inverse=True,
        )
        faces = idx.reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        # Clipping can produce slivers which collapse at GLB float32 precision.
        local = (mesh.vertices - off) @ axs.T
        n = np.cross(
            local[faces[:, 1]] - local[faces[:, 0]],
            local[faces[:, 2]] - local[faces[:, 0]],
        )
        reverse = n[:, 2] < 0
        faces[reverse] = faces[reverse, ::-1]
        mesh.faces = faces
        mesh.update_faces((mesh.area_faces > 1e-10) & (abs(n[:, 2]) > 1e-10))
        mesh.remove_unreferenced_vertices()
        scene.add_geometry(mesh, geom_name="stereo-gap", node_name="stereo-gap")
    asset = OUT / "stereo-gap.glb"
    scene.export(asset)
    receipt = {
        "protocol_sha256": PROTOCOL,
        "w06_construction_sha256": w06.digest(w06.HERE / "construction.json"),
        "source_glb_sha256": w06.digest(baseline),
        "output_sha256": w06.digest(asset),
        "camera_pool": len(views),
        "pairs": [
            dict(
                a=views[i].name, b=views[j].name, common_tracks=n, angle_deg=ang, **row
            )
            for (i, j, n, ang), row in zip(pairs, counts, strict=True)
        ],
        "images_sha256": {
            v.name: w06.digest(w06.ROOT / "images_2" / v.name) for v in views
        },
        "grid_sites": depth.size,
        "supported_sites": int(np.isfinite(depth).sum()),
        "supported_grid_faces": len(proposed),
        "sparse_faces": len(sparse.faces),
        "new_faces": len(scene.geometry["stereo-gap"].faces) if len(addition) else 0,
        "construction_seconds": perf_counter() - start,
    }
    w06.write(HERE / "construction.json", receipt)
    print(
        {
            k: receipt[k]
            for k in (
                "supported_sites",
                "grid_sites",
                "new_faces",
                "construction_seconds",
            )
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
