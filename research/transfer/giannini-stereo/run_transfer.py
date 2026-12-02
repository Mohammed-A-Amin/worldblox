"""Dry-run the fixed Giannini constructor on an ETH3D calibrated pinhole scene."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import trimesh
from frame import CAL, DATA, HERE, OUT, photometric, w06
from guard import first_premature
from scipy.spatial import cKDTree

PROTO = "bc3e648deb2c3c11634aad5e9c96c353b66b28ef369614fc28779c565fbcc5f8"
TO_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def source(reg):
    rec = pycolmap.Reconstruction(CAL)
    pts = rec.points3D
    ids = np.array(sorted(pts), dtype=np.int64)
    qual = np.array(
        [pts[int(i)].track.length() >= 3 and pts[int(i)].error <= 1.5 for i in ids]
    )
    ids = ids[qual]
    xyz = np.array([pts[int(i)].xyz for i in ids])
    source = ids % 5 != 0
    local = w06.local_xyz(xyz, reg)
    return rec, ids[source], xyz[source], local[source]


def make_view(name, image, rec, src_ids, src_xyz, targets, reg):
    cam = rec.cameras[image.camera_id]
    path = DATA / "images" / image.name
    full = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if full.shape != (cam.height, cam.width):
        raise ValueError(f"Camera dimensions differ for {name}")
    scale = 1504 / max(full.shape)
    dims = (round(full.shape[1] * scale), round(full.shape[0] * scale))
    gray = cv2.resize(full, dims, interpolation=cv2.INTER_AREA)
    ratio = np.array(dims) / np.array([cam.width, cam.height])
    obs = [p for p in image.points2D if p.has_point3D()]
    oid = np.asarray([p.point3D_id for p in obs])
    mask = np.isin(oid, src_ids)
    oid = oid[mask]
    xy = np.asarray([p.xy for p in obs])[mask] * ratio
    dt = image.cam_from_world().matrix()
    z = src_xyz[np.searchsorted(src_ids, oid)] @ dt[2, :3] + dt[2, 3]
    return photometric.View(
        name,
        gray,
        cam,
        dt[:, :3],
        dt[:, 3],
        w06.local_xyz(image.projection_center(), reg),
        targets.intersection(oid),
        cKDTree(xy),
        z,
        ratio,
    )


def native_coordinates(reg, xyz):
    return (xyz @ reg["local_axes"] + np.asarray(reg["point_origin"])) @ TO_GLTF


def mesh_of(reg, vertices, faces):
    out = trimesh.Trimesh(native_coordinates(reg, vertices), faces, process=False)
    out.remove_unreferenced_vertices()
    return out


def local_mesh(reg, mesh):
    return trimesh.Trimesh(
        w06.local_xyz(mesh.vertices @ TO_GLTF.T, reg), mesh.faces, process=False
    )


def input_rays(images, names, ids, local, reg):
    origins = []
    dest = []
    for name in names:
        im = images[name]
        seen = np.asarray([p.point3D_id for p in im.points2D if p.has_point3D()])
        seen = seen[np.isin(seen, ids)]
        q = local[np.searchsorted(ids, seen)]
        origins.append(
            np.broadcast_to(w06.local_xyz(im.projection_center(), reg), q.shape)
        )
        dest.append(q)
    origins = np.vstack(origins)
    directions = np.vstack(dest) - origins
    length = np.linalg.norm(directions, axis=1)
    return origins, directions / length[:, None], length


def export_pair(base, addition, name):
    scene = trimesh.Scene()
    scene.add_geometry(base, geom_name="original-sparse", node_name="original-sparse")
    if len(addition.faces):
        scene.add_geometry(addition, geom_name="stereo-gap", node_name="stereo-gap")
    scene.export(OUT / (name + ".glb"))


def execute():
    OUT.mkdir(exist_ok=True, parents=True)
    t0 = perf_counter()
    frame = w06.read(HERE / "frame.json")
    if w06.digest(HERE / "PLAN.md") != PROTO or frame["protocol_sha256"] != PROTO:
        raise ValueError("Changed frozen experiment")
    reg = frame | frame["W09_compat"]
    for fname, sha in frame["calibration_sha256"].items():
        if w06.digest(CAL / fname) != sha:
            raise ValueError("Changed camera solution")
    rec, ids, xyz, local = source(reg)
    images = {Path(im.name).name: im for im in rec.images.values()}
    eligible = w06.eligibility(local, reg)
    target = set(ids[eligible].tolist())
    verts, faces = w06.geometry(local[eligible])
    orig = mesh_of(reg, verts, faces)
    orig.export(OUT / "sparse.glb")
    flatverts = verts.copy()
    flatverts[:, 2] = np.median(local[eligible, 2])
    mesh_of(reg, flatverts, faces).export(OUT / "support-flat.glb")
    flat = np.array(
        [[-6.0, -7.9, 0.0], [6.0, -7.9, 0.0], [6.0, 0.1, 0.0], [-6.0, 0.1, 0.0]]
    )
    mesh_of(reg, flat, [[0, 1, 2], [2, 3, 0]]).export(OUT / "flat.glb")
    orig = trimesh.load(OUT / "sparse.glb", force="scene").to_geometry()
    base = local_mesh(reg, orig)
    views = [
        make_view(name, images[name], rec, ids, xyz, target, reg)
        for name in frame["camera_candidates"]
    ]
    pairs = photometric.pair_selection(views, reg)
    x = np.arange(-6 + 0.025, 6, 0.05)
    y = np.arange(-7.9 + 0.025, 0.1, 0.05)
    xx, yy = np.meshgrid(x, y)
    z, counts = photometric.sweep(views, pairs, xx, yy, reg)
    pieces = photometric.gap_triangles(photometric.triangles(xx, yy, z), base.triangles)
    shifted = native_coordinates(reg, pieces).astype(np.float32)
    newverts, idx = np.unique(shifted.reshape(-1, 3), axis=0, return_inverse=True)
    newfaces = idx.reshape(-1, 3)
    q = w06.local_xyz(newverts @ TO_GLTF.T, reg)
    tri = q[newfaces]
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    newfaces[nz < 0] = newfaces[nz < 0, ::-1]
    added = trimesh.Trimesh(newverts, newfaces, process=False)
    added.update_faces((added.area_faces > 1e-10) & (abs(nz) > 1e-10))
    added.remove_unreferenced_vertices()
    export_pair(orig, added, "stereo")
    t1 = perf_counter()
    guard_names = frame["guard_camera_names"]
    o, d, length = input_rays(images, guard_names, ids, local, reg)
    orgbad, _ = first_premature(base, o, d, length)
    ok = np.ones(len(o), bool)
    ok[orgbad] = False
    remaining = np.flatnonzero(ok)
    q = w06.local_xyz(added.vertices @ TO_GLTF.T, reg)
    live = np.arange(len(added.faces))
    iterations = []
    while len(remaining) and len(live):
        m = trimesh.Trimesh(q, added.faces[live], process=False)
        obstructed, hit = first_premature(
            m, o[remaining], d[remaining], length[remaining]
        )
        if not len(hit):
            break
        marked = np.unique(hit)
        iterations.append({"rays": len(obstructed), "faces": len(marked)})
        remaining = remaining[obstructed]
        live = np.delete(live, marked)
    kept = trimesh.Trimesh(added.vertices.copy(), added.faces[live], process=False)
    kept.remove_unreferenced_vertices()
    export_pair(orig, kept, "guarded")
    reopened = trimesh.load(OUT / "guarded.glb", force="scene")
    sparse = reopened.geometry["original-sparse"]
    np.testing.assert_array_equal(sparse.vertices, orig.vertices)
    np.testing.assert_array_equal(sparse.faces, orig.faces)
    if len(live):
        if not np.array_equal(
            reopened.geometry["stereo-gap"].triangles, added.triangles[live]
        ):
            raise ValueError("Guard altered a surviving triangle")
        leftover, _ = first_premature(
            local_mesh(reg, reopened.geometry["stereo-gap"]), o[ok], d[ok], length[ok]
        )
        if len(leftover):
            raise ValueError("New obstruction survived the source guard")
    names = ["flat", "support-flat", "sparse", "stereo", "guarded"]
    row = {
        "frame_sha256": w06.digest(HERE / "frame.json"),
        "protocol_sha256": PROTO,
        "exports": {k: w06.digest(OUT / (k + ".glb")) for k in names},
        "eligible_source_tracks": int(eligible.sum()),
        "sparse_triangles": len(orig.faces),
        "accepted_grid_sites": int(np.isfinite(z).sum()),
        "grid_sites": z.size,
        "stereo_added_triangles": len(added.faces),
        "guarded_added_triangles": len(live),
        "camera_pool": len(views),
        "camera_pairs": [
            {"a": views[i].name, "b": views[j].name, "common": n, "angle": a, **stat}
            for (i, j, n, a), stat in zip(pairs, counts, strict=True)
        ],
        "image_sha256": {
            v.name: w06.digest(DATA / "images" / images[v.name].name) for v in views
        },
        "guard": {
            "cameras": len(guard_names),
            "rays": len(o),
            "original_premature_rays": len(orgbad),
            "originally_clear_rays": int(ok.sum()),
            "remaining_source_conflicts": 0,
            "iterations": iterations,
        },
        "sparse_identical_on_reopening": True,
        "construction_seconds": t1 - t0,
        "guard_seconds": perf_counter() - t1,
        "source_scripts": {
            str(p.relative_to(Path.cwd())): w06.digest(p)
            for p in (
                photometric.HERE / "construct.py",
                photometric.HERE / "guard.py",
                w06.HERE / "reconstruct.py",
            )
        },
    }
    w06.write(HERE / "construction.json", row)
    print(
        {
            k: row[k]
            for k in [
                "eligible_source_tracks",
                "sparse_triangles",
                "accepted_grid_sites",
                "grid_sites",
                "stereo_added_triangles",
                "guarded_added_triangles",
                "guard",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    execute()
