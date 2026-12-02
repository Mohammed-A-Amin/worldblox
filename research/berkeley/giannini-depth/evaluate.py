"""Evaluate sealed meshes on previously withheld W06 evidence in the unchanged frame."""

from importlib import import_module
from time import perf_counter

import numpy as np
import shapely
import trimesh
from construct import HERE, OUT, transform, w06

wgrade = import_module("grade")  # W06 module path is installed by construct


def get_meshes(reg):
    seal = w06.read(HERE / "construction.json")
    names = ("map-flat", "support-flat", "native-relief")
    meshes = {}
    for name in names:
        path = w06.ROOT / (name + ".glb")
        if w06.digest(path) != reg["exports"][name]:
            raise ValueError("Changed W06 export")
        meshes[name] = trimesh.load(path, force="scene").to_geometry()
    asset = OUT / "stereo-gap.glb"
    if w06.digest(asset) != seal["output_sha256"]:
        raise ValueError("Changed W09 export")
    scene = trimesh.load(asset, force="scene")
    f = scene.geometry["w06-sparse"]
    np.testing.assert_array_equal(meshes["native-relief"].faces, f.faces)
    np.testing.assert_array_equal(meshes["native-relief"].vertices, f.vertices)
    meshes["stereo-gap"] = scene.to_geometry()
    return meshes


def areal_support(tris, reg):
    bottom = reg["pavement_m"] - reg["world_origin"][1] + 0.15
    total = reg["span_m"] * (0.1 - bottom)
    area = shapely.union_all(shapely.polygons(tris[:, :, :2])).area
    return {
        "envelope_m2": total,
        "covered_m2": area,
        "unsupported_m2": total - area,
        "pct_covered": 100 * area / total,
    }


def score(sites, tris, new_key="stereo-gap"):
    predictions = {}
    out = {}
    for k, faces in tris.items():
        pred, conflicts = wgrade.intersect(faces, sites[:, :2])
        predictions[k] = pred
        out[k] = dict(
            wgrade.statistics(sites[:, 2], pred), ambiguous_intersections=conflicts
        )
    old, new = predictions["native-relief"], predictions[new_key]
    exists, tested = np.isfinite(old), np.isfinite(new)
    for subset, sel in [
        ("common_sparse_stereo", exists & tested),
        ("new_support", ~exists & tested),
    ]:
        out[subset] = {
            k: wgrade.statistics(sites[sel, 2], pred[sel])
            for k, pred in predictions.items()
        }
    out["lost_sparse_sites"] = int((exists & ~tested).sum())
    out["changed_common_over_1mm"] = int(
        (np.abs(old[tested & exists] - new[tested & exists]) > 0.001).sum()
    )
    return out


def ray_dist(mesh, camera, target):
    v = target - camera
    v /= np.linalg.norm(v, axis=1)[:, None]
    starts = np.broadcast_to(camera, v.shape)
    points, rays, _ = mesh.ray.intersects_location(starts, v, multiple_hits=False)
    dist = np.full(len(target), np.nan)
    if len(rays):
        dist[rays] = np.linalg.norm(points - camera, axis=1)
    return dist


def ray_checks(rec, hold_ids, hold_q, meshes, reg, new_key="stereo-gap"):
    held = set(hold_ids.tolist())
    rows = {}
    arrays = {name: [] for name in meshes}
    observed = []
    track_set = set()
    for image in sorted((w06.ROOT / "images_2").glob("frame_*.jpeg")):
        im = rec.find_image_with_name(image.name)
        ids = sorted({p.point3D_id for p in im.points2D if p.point3D_id in held})
        if not ids:
            continue
        if len(ids) > 100:
            ids = np.asarray(ids)[np.linspace(0, len(ids) - 1, 100).astype(int)]
        track_set.update(ids)
        inds = np.searchsorted(hold_ids, ids)
        q = hold_q[inds]
        eye = w06.local_xyz(im.projection_center(), reg)
        obs = np.linalg.norm(q - eye, axis=1)
        observed.append(obs)
        rows[image.name] = len(q)
        for k, mesh in meshes.items():
            arrays[k].append(ray_dist(mesh, eye, q))
    actual = np.concatenate(observed)
    estimates = {k: np.concatenate(v) for k, v in arrays.items()}
    details = {}
    for k, v in estimates.items():
        hit = np.isfinite(v)
        details[k] = {
            "total": len(v),
            "hit": int(hit.sum()),
            "no_hit": int((~hit).sum()),
            "premature_over_25cm": int((actual - v > 0.25).sum()),
            "late_over_25cm": int((v - actual > 0.25).sum()),
            "within_25cm": int((abs(actual - v) <= 0.25).sum()),
        }
    old, new = estimates["native-relief"], estimates[new_key]
    new_early = (actual - new > 0.25) & ~(actual - old > 0.25)
    no_old_hit = ~np.isfinite(old)
    return {
        "methods": details,
        "raw_tracks": len(track_set),
        "observations_per_camera": rows,
        "new_premature_over_25cm": int(new_early.sum()),
        "fixed_premature_over_25cm": int(
            ((actual - old > 0.25) & ~(actual - new > 0.25)).sum()
        ),
        "rays_gaining_a_hit": int((no_old_hit & np.isfinite(new)).sum()),
        "previously_missing_now_within_25cm": int(
            (no_old_hit & (abs(actual - new) <= 0.25)).sum()
        ),
    }


def main():
    start = perf_counter()
    reg = w06.read(w06.HERE / "construction.json")
    meshes = get_meshes(reg)
    axes, off = transform(reg)
    tris = {k: (mesh.triangles - off) @ axes.T for k, mesh in meshes.items()}
    rec, ids, xyz, good = w06.load_split()
    sel = good & (ids % 5 == 0)
    local, ids = w06.local_xyz(xyz[sel], reg), ids[sel]
    usable = w06.eligibility(local, reg)
    held, held_ids = local[usable], ids[usable]
    references = {"withheld_same_capture_tracks": w06.pool(held, 0.10)}
    for label in ["primary_lidar", "evaluation_only_lidar"]:
        references[label] = wgrade.airborne(label, reg)
    area = {k: areal_support(v, reg) for k, v in tris.items()}
    scores = {k: score(v, tris) for k, v in references.items()}
    local_meshes = {
        k: trimesh.Trimesh((m.vertices - off) @ axes.T, m.faces, process=False)
        for k, m in meshes.items()
    }
    rays = ray_checks(rec, held_ids, held, local_meshes, reg)
    report = {
        "input_seal_sha256": w06.digest(HERE / "construction.json"),
        "original_sparse_geometry_reopened_identical": True,
        "area": area,
        "grades": scores,
        "held_camera_rays": rays,
        "wall_time_seconds": perf_counter() - start,
    }
    w06.write(HERE / "results.json", report)
    print(
        {
            k: [
                v["native-relief"]["covered"],
                v["stereo-gap"]["covered"],
                v["stereo-gap"]["total"],
            ]
            for k, v in scores.items()
        },
        flush=True,
    )
    print(rays["methods"], flush=True)


if __name__ == "__main__":
    main()
