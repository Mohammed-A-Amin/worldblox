"""Build real, measured surface patches from one terrestrial station at several resolutions."""

import argparse
import sys
from hashlib import file_digest, sha256
from time import perf_counter

import numpy as np
import trimesh
from experiment import HERE, OUT, read, write_json
from fit import DATA, SOURCE_TO_GLTF, cameras
from survey import station_data

METHODS = ("full_flat", "flat", "median", "relief4", "relief8", "relief12")


def regions(region):
    if region == "facade":
        sys.path.insert(0, str(HERE.parent / "eth3d-facade"))
        import scene

        scene.bind_geometry()
        folder = scene.SOURCE / "dslr_scan_eval"
        groups = ("a", "b")
    else:
        folder = DATA / "dslr_scan_eval"
        groups = ("anchor307", "anchor308")
    patches = []
    omitted = []
    for group in groups:
        geometry = read(OUT / ("survey-" + region + "-" + group + "-local.json"))
        camname = geometry["construction_views"][0]
        camera = cameras([camname], {camname: [1000, 666]})[camname]
        for idx, op in enumerate(geometry["openings"]):
            key = group + "-" + str(idx)
            q = np.asarray(op["corners_m"])
            c = q.mean(0)
            inward = np.array(op["plane_normal"], float)
            inward /= np.linalg.norm(inward)
            if inward @ (c - camera["center"]) < 0:
                inward = -inward
            up = np.array([0.0, 0.0, 1.0]) - inward * inward[2]
            if np.linalg.norm(up) < 0.1:
                omitted.append({"key": key, "reason": "nonvertical_facade"})
                continue
            up /= np.linalg.norm(up)
            right = np.cross(up, inward)
            if (q[1] - q[0]) @ right < 0:
                right = -right
            basis = np.array([right, up, inward])
            uv = (q - c) @ basis[:2].T
            mins = uv.min(0) - 0.25
            n = np.ceil((uv.max(0) + 0.25 - mins) / 0.04).astype(int)
            size = n * 0.04
            if max(size) > 12:
                omitted.append(
                    {
                        "key": key,
                        "reason": "larger_than_registered_limit",
                        "size": size.tolist(),
                    }
                )
                continue
            origin = c + mins @ basis[:2]
            patches.append(
                {
                    "key": key,
                    "group": group,
                    "opening_index": idx,
                    "origin": origin.tolist(),
                    "basis": basis.tolist(),
                    "size": size.tolist(),
                    "methods": {},
                }
            )
    return folder, patches, omitted


def collect(folder, station, patches):
    """Stream only local in-bounds samples, positive depth is behind the inferred wall."""
    _, data, transform = station_data(folder, station)
    frames = []
    for p in patches:
        origin = np.array(p["origin"])
        basis = np.array(p["basis"])
        w, h = p["size"]
        extent = np.array(
            [[x, y, z] for x in (0, w) for y in (0, h) for z in (-0.2, 0.6)]
        )
        vertices = origin + extent @ basis
        frames.append(
            (
                p["key"],
                origin,
                basis,
                np.array([w, h]),
                vertices.min(0),
                vertices.max(0),
            )
        )
    out = {p["key"]: [] for p in patches}
    for offset in range(0, len(data), 250000):
        xyz = (
            np.asarray(data[offset : offset + 250000], float) @ transform[:3, :3].T
            + transform[:3, 3]
        )
        for key, origin, basis, size, lower, upper in frames:
            selected = (
                (xyz[:, 0] >= lower[0])
                & (xyz[:, 0] <= upper[0])
                & (xyz[:, 1] >= lower[1])
                & (xyz[:, 1] <= upper[1])
                & (xyz[:, 2] >= lower[2])
                & (xyz[:, 2] <= upper[2])
            )
            if not selected.any():
                continue
            local = (xyz[selected] - origin) @ basis.T
            keep = (
                ((local[:, :2] >= 0) & (local[:, :2] < size)).all(1)
                & (local[:, 2] >= -0.2)
                & (local[:, 2] <= 0.6)
            )
            if keep.any():
                out[key].append(local[keep])
    return {
        key: np.vstack(items) if items else np.empty((0, 3))
        for key, items in out.items()
    }


def grid(points, size, step):
    # Only centers physically inside the registered patch are eligible.
    shape = np.ceil(np.array(size) / step - 0.5 - 1e-9).astype(int)[::-1]
    depths = np.full(shape, np.nan)
    if not len(points):
        return depths
    xy = np.floor(points[:, :2] / step).astype(int)
    inside = ((xy >= 0) & (xy < shape[::-1])).all(1)
    ids = xy[inside, 1] * shape[1] + xy[inside, 0]
    values = points[inside, 2]
    if not len(ids):
        return depths
    order = np.lexsort((values, ids))
    cells, first, counts = np.unique(ids[order], return_index=True, return_counts=True)
    sorted_z = values[order]

    def percentile(q):
        rank = (counts - 1) * q
        low = rank.astype(int)
        t = rank - low
        return (1 - t) * sorted_z[first + low] + t * sorted_z[
            first + np.ceil(rank).astype(int)
        ]

    valid = (counts >= 3) & ((percentile(0.9) - percentile(0.1)) <= 0.08)
    depths.flat[cells[valid]] = percentile(0.5)[valid]
    return depths


def triangulate(depths, step):
    h, w = depths.shape
    if h < 2 or w < 2:
        return np.empty((0, 3)), np.empty((0, 3), int)
    iy, ix = np.indices((h, w))
    vertices = np.column_stack(
        [(ix.ravel() + 0.5) * step, (iy.ravel() + 0.5) * step, depths.ravel()]
    )
    idx = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()
    faces = np.vstack(
        [
            np.column_stack([idx, idx + 1, idx + w + 1]),
            np.column_stack([idx, idx + w + 1, idx + w]),
        ]
    )
    d = vertices[faces, 2]
    faces = faces[np.isfinite(d).all(1) & (np.ptp(d, axis=1) <= 0.12)]
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), int)
    use, inverse = np.unique(faces, return_inverse=True)
    return vertices[use], inverse.reshape(faces.shape)


def insert(scene, key, uvd, faces, patch):
    if not len(faces):
        return {"node": None, "triangles": 0}
    basis = np.array(patch["basis"])
    xyz = np.array(patch["origin"]) + uvd @ basis
    # Front of the observed relief should face the source.
    if np.cross(basis[0], basis[1]) @ basis[2] > 0:
        faces = faces[:, [0, 2, 1]]
    mesh = trimesh.Trimesh(xyz @ SOURCE_TO_GLTF.T, faces, process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            doubleSided=True, roughnessFactor=1.0
        )
    )
    scene.add_geometry(mesh, node_name=key, geom_name=key)
    return {"node": key, "triangles": len(faces)}


def build(region):
    start = perf_counter()
    folder, patches, omitted = regions(region)
    folder_out = OUT / "relief" / region
    folder_out.mkdir(parents=True, exist_ok=True)
    station = "scan1.ply"
    src = collect(folder, station, patches)
    captured = perf_counter()
    scenes = {name: trimesh.Scene() for name in METHODS}
    for p in patches:
        key = p["key"]
        w, h = p["size"]
        p["input_returns"] = len(src[key])
        p["methods"]["full_flat"] = insert(
            scenes["full_flat"],
            key,
            np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]),
            np.array([[0, 1, 2], [0, 2, 3]]),
            p,
        )
        for variant, step in (("relief4", 0.04), ("relief8", 0.08), ("relief12", 0.12)):
            depths = grid(src[key], p["size"], step)
            vertices, faces = triangulate(depths, step)
            p["methods"][variant] = insert(scenes[variant], key, vertices, faces, p)
            if variant == "relief4":
                for control, dep in (
                    ("flat", 0.0),
                    (
                        "median",
                        np.nanmedian(depths) if np.isfinite(depths).any() else 0.0,
                    ),
                ):
                    fixed = vertices.copy()
                    fixed[:, 2] = dep
                    p["methods"][control] = insert(
                        scenes[control], key, fixed, faces, p
                    )
    assets = {}
    digests = {}
    for key, scene in scenes.items():
        if not scene.geometry:
            assets[key] = None
            continue
        asset = folder_out / (key + ".glb")
        asset.write_bytes(scene.export(file_type="glb"))
        assets[key] = asset.name
        digests[key] = sha256(asset.read_bytes()).hexdigest()
    with (folder / station).open("rb") as f:
        source_sha = file_digest(f, "sha256").hexdigest()
    out = {
        "scene": region,
        "source_station": station,
        "source_sha256": source_sha,
        "patches": patches,
        "omitted": omitted,
        "assets": assets,
        "sha256": digests,
        "read_seconds": captured - start,
        "mesh_seconds": perf_counter() - captured,
    }
    write_json(folder_out / "manifest.json", out)
    print(
        region,
        len(patches),
        len(omitted),
        {m: sum(p["methods"][m]["triangles"] for p in patches) for m in METHODS},
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("region", choices=("courtyard", "facade"))
    build(cli.parse_args().region)
