"""Eliminate added faces that obstruct any previously clear construction sightline."""

from time import perf_counter

import numpy as np
import trimesh
from construct import HERE, OUT, transform, w06
from trimesh.ray.ray_pyembree import RayMeshIntersector

PROTOCOL = "b6b88dca233fefd34b9c5ccc454908f06da841a9ba53996b2d0aedd47f5a84db"


def observed_rays(reg):
    rec, ids, xyz, good = w06.load_split()
    take = good & (ids % 5 != 0)
    xyz = w06.local_xyz(xyz[take], reg)
    ids = ids[take]
    valid = set(ids.tolist())
    target_indices = []
    camera_indices = []
    cameras = []
    for i, camera_id in enumerate(sorted(rec.images)):
        im = rec.images[camera_id]
        cameras.append(w06.local_xyz(im.projection_center(), reg))
        visible = [p.point3D_id for p in im.points2D if p.point3D_id in valid]
        target_indices.extend(np.searchsorted(ids, visible))
        camera_indices.extend([i] * len(visible))
    ray_o = np.array(cameras)[camera_indices]
    dest = xyz[target_indices]
    direction = dest - ray_o
    length = np.linalg.norm(direction, axis=1)
    return ray_o, direction / length[:, None], length, len(cameras)


def first_premature(mesh, origins, dirs, observed):
    """Query nearest hit, then calculate true metric distance in float64."""
    query = RayMeshIntersector(mesh)
    ids = []
    faces = []
    for i in range(0, len(origins), 100000):
        o = origins[i : i + 100000]
        v = dirs[i : i + 100000]
        face = query.intersects_first(o, v)
        ix = np.flatnonzero(face >= 0)
        hit = face[ix]
        n = mesh.face_normals[hit]
        a = mesh.triangles[hit, 0]
        t = np.einsum("ij,ij->i", n, a - o[ix]) / np.einsum("ij,ij->i", n, v[ix])
        bad = (t > 0) & (t < observed[i + ix] - 0.25)
        ids.append(ix[bad] + i)
        faces.append(hit[bad])
    return np.concatenate(ids), np.concatenate(faces)


def main():
    t0 = perf_counter()
    if w06.digest(HERE / "guard-protocol.md") != PROTOCOL:
        raise ValueError("Changed W09b protocol")
    seal = w06.read(HERE / "construction.json")
    source = OUT / "stereo-gap.glb"
    if w06.digest(source) != seal["output_sha256"]:
        raise ValueError("Changed W09 GLB")
    scene = trimesh.load(source, force="scene")
    reg = w06.read(w06.HERE / "construction.json")
    axs, off = transform(reg)
    orig = scene.geometry["w06-sparse"]
    added = scene.geometry["stereo-gap"]
    coordinates = (added.vertices - off) @ axs.T
    base = trimesh.Trimesh((orig.vertices - off) @ axs.T, orig.faces, process=False)
    o, d, length, nviews = observed_rays(reg)
    orig_bad, _ = first_premature(base, o, d, length)
    eligible = np.ones(len(o), bool)
    eligible[orig_bad] = False
    active = np.flatnonzero(eligible)
    live = np.arange(len(added.faces))
    iterations = []
    while len(active) and len(live):
        new = trimesh.Trimesh(coordinates, added.faces[live], process=False)
        obstructed, hit = first_premature(new, o[active], d[active], length[active])
        if not len(hit):
            break
        marked = np.unique(hit)
        iterations.append(
            {"obstructed_rays": len(obstructed), "faces_removed": len(marked)}
        )
        # Unaffected rays stay clear after removal. Recast affected rays to find hidden overlaps.
        active = active[obstructed]
        live = np.delete(live, marked)
    remaining = trimesh.Trimesh(
        added.vertices.copy(), added.faces[live].copy(), process=False
    )
    remaining.remove_unreferenced_vertices()
    output = trimesh.Scene()
    output.add_geometry(orig, geom_name="w06-sparse", node_name="w06-sparse")
    if len(live):
        output.add_geometry(remaining, geom_name="stereo-gap", node_name="stereo-gap")
    path = OUT / "stereo-gap-guarded.glb"
    output.export(path)
    reopened = trimesh.load(path, force="scene")
    for key in ("vertices", "faces"):
        np.testing.assert_array_equal(
            getattr(reopened.geometry["w06-sparse"], key), getattr(orig, key)
        )
    survivor = reopened.geometry["stereo-gap"]
    np.testing.assert_array_equal(survivor.triangles, added.triangles[live])
    local = trimesh.Trimesh(
        (survivor.vertices - off) @ axs.T, survivor.faces, process=False
    )
    leftover, _ = first_premature(local, o[eligible], d[eligible], length[eligible])
    if len(leftover):
        raise ValueError("Guard left a premature source ray after reopening")
    row = {
        "protocol_sha256": PROTOCOL,
        "w09_sha256": w06.digest(source),
        "guarded_sha256": w06.digest(path),
        "all_registered_cameras": nviews,
        "construction_rays": len(o),
        "original_premature": len(orig_bad),
        "original_clear_rays": int(eligible.sum()),
        "new_premature_reopened": len(leftover),
        "iterations": iterations,
        "added_faces_before": len(added.faces),
        "added_faces_after": len(live),
        "sparse_identical": True,
        "surviving_triangles_identical": True,
        "seconds": perf_counter() - t0,
    }
    w06.write(HERE / "guard-construction.json", row)
    print(row, flush=True)


if __name__ == "__main__":
    main()
