"""Fill observed relief conservatively with coarse surfaces and positive construction-ray evidence."""

import argparse
import shutil
from hashlib import sha256
from time import perf_counter

import numpy as np
import trimesh
from experiment import OUT, read, write_json
from fit import SOURCE_TO_GLTF
from grade_relief import physical
from relief import collect, grid, insert, regions, triangulate
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree
from survey import station_data


def passing_beams(folder, patches):
    _, raw, transform = station_data(folder, "scan1.ply")
    origin = transform[:3, 3]
    frames = []
    result = {}
    for p in patches:
        base = np.asarray(p["origin"])
        basis = np.asarray(p["basis"])
        scanner = (origin - base) @ basis.T
        w, h = p["size"]
        shape = tuple(np.rint(np.asarray(p["size"]) / 0.04).astype(int)[::-1])
        result[p["key"]] = np.zeros(shape, int)
        if scanner[2] >= 0:
            continue
        corners = base + np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]) @ basis
        directions = corners - origin
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        axis = directions.sum(0)
        axis /= np.linalg.norm(axis)
        # The bounded quadrilateral lies inside its convex spherical cap.
        radius = np.linalg.norm(directions - axis, axis=1).max() + 1e-7
        frames.append((p["key"], base, basis, scanner, np.array([w, h]), axis, radius))
    for start in range(0, len(raw), 500000):
        relative = np.asarray(raw[start : start + 500000], float) @ transform[:3, :3].T
        ranges = np.linalg.norm(relative, axis=1)
        good = ranges > 0.01
        dirs = relative[good] / ranges[good, None]
        rr = ranges[good]
        tree = cKDTree(dirs)
        for key, _, basis, scanner, size, axis, radius in frames:
            idx = np.asarray(tree.query_ball_point(axis, radius), int)
            if not len(idx):
                continue
            local = dirs[idx] @ basis.T
            valid = (local[:, 2] >= 0.30) & (scanner[2] + rr[idx] * local[:, 2] >= 0.70)
            lines = local[valid]
            at = scanner[:2] - scanner[2] * lines[:, :2] / lines[:, 2, None]
            inside = ((at >= 0) & (at < size)).all(1)
            xy = np.floor(at[inside] / 0.04).astype(int)
            np.add.at(result[key], (xy[:, 1], xy[:, 0]), 1)
    return result


def construct(region):
    start = perf_counter()
    src = OUT / "simplified" / region
    dst = OUT / "filled" / region
    dst.mkdir(parents=True, exist_ok=True)
    manifest = read(src / "manifest.json")
    folder, patches, _ = regions(region)
    if [(p["key"], p["basis"]) for p in patches] != [
        (p["key"], p["basis"]) for p in manifest["patches"]
    ]:
        raise ValueError("Changed incoming wall geometry")
    src_points = collect(folder, "scan1.ply", patches)
    beams = passing_beams(folder, patches)
    source_scenes = {}
    for method, name in manifest["assets"].items():
        if name:
            if (
                sha256((src / name).read_bytes()).hexdigest()
                != manifest["sha256"][method]
            ):
                raise ValueError("Changed physical surface")
            shutil.copyfile(src / name, dst / name)
            if method in ("relief8", "relief12"):
                source_scenes[method] = trimesh.load(
                    src / name, force="scene", process=False
                )
    scenes = {k: trimesh.Scene() for k in ("hierarchy", "fill_flat", "guarded")}
    for p in manifest["patches"]:
        key = p["key"]
        fine = grid(src_points[key], p["size"], 0.04)
        yy, xx = np.indices(fine.shape)
        sites = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5]) * 0.04
        hierarchical = fine.copy()
        for method in ("relief8", "relief12"):
            z, _ = physical(p, method, source_scenes[method], sites, SOURCE_TO_GLTF)
            missing = ~np.isfinite(hierarchical)
            hierarchical[missing] = z.reshape(fine.shape)[missing]
        near_plane = np.isfinite(fine) & (abs(fine) <= 0.03)
        distance = (
            distance_transform_edt(~near_plane) * 0.04
            if near_plane.any()
            else np.full(fine.shape, np.inf)
        )
        veto = binary_dilation(beams[key] >= 3, structure=np.ones((3, 3), bool))
        guarded = hierarchical.copy()
        guarded[~np.isfinite(guarded) & (distance <= 0.12)] = 0
        guarded[~np.isfinite(fine) & veto] = np.nan
        p["ray_through_cells"] = int((beams[key] >= 3).sum())
        p["neighbor_veto_cells"] = int(veto.sum())
        for method, depth in (
            ("hierarchy", hierarchical),
            ("fill_flat", np.nan_to_num(hierarchical, nan=0.0)),
            ("guarded", guarded),
        ):
            vertices, faces = triangulate(depth, 0.04)
            p["methods"][method] = insert(scenes[method], key, vertices, faces, p)
    for method, scene in scenes.items():
        file = dst / (method + ".glb")
        file.write_bytes(scene.export(file_type="glb"))
        manifest["assets"][method] = file.name
        manifest["sha256"][method] = sha256(file.read_bytes()).hexdigest()
    manifest["fill_seconds"] = perf_counter() - start
    write_json(dst / "manifest.json", manifest)
    print(
        region,
        len(patches),
        sum(p["ray_through_cells"] for p in manifest["patches"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=("courtyard", "facade"))
    construct(p.parse_args().region)
