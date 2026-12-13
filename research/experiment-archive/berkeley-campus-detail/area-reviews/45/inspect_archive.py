from pathlib import Path
import json

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once

HERE = Path(__file__).resolve().parent
BUILD = Path("build")
NATIVE = BUILD / "berkeley-campus-detail/ground-photo-final"
ARCHIVE = BUILD / "berkeley-campus-entry-piers"
FEATURE = "r94099"


def read(path):
    return json.loads(path.read_text())


def world_to_wall():
    with np.load(BUILD / "facade-strips/valley-0-19.npz") as data:
        a, d, v = (data[key] for key in ("a", "d", "v"))
    return np.array([[d[0], 0, d[1], -d @ a], [v[0], 0, v[1], -v @ a],
                     [0, 1, 0, 0], [0, 0, 0, 1]])


def native():
    origin = np.array(read(NATIVE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    payload, modules, blobs, _, _ = load_place(once(NATIVE))
    triangles = {}
    for part in payload["meshes"]:
        if FEATURE in part["node"]:
            xyz = geometry_columns(part, blobs[part["key"]])[0].astype(np.float64)
            world = (xyz + part["center"]) * payload["metersPerStud"] + origin
            triangles.setdefault(part["node"], []).append(world)
    bodies = {}
    for name, pieces in triangles.items():
        xyz = np.concatenate(pieces)
        bodies[name] = trimesh.Trimesh(xyz.reshape(-1, 3), np.arange(xyz.size // 3).reshape(-1, 3),
                                       process=False).apply_transform(world_to_wall())
    placements = [
        p for p in modules["modules"] if p.get("feature") == FEATURE or FEATURE in p.get("wall", "")
    ]
    kits = {}
    for part in payload["meshes"]:
        if part["node"] in {"Kit-" + p["kit"] for p in placements}:
            corners = geometry_columns(part, blobs[part["key"]])[0].astype(np.float64)
            kits.setdefault(part["node"][4:], []).append((corners + part["center"]) * payload["metersPerStud"])
    return origin, payload["metersPerStud"], bodies, placements, kits


def archive():
    manifest = read(ARCHIVE / "manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scene = trimesh.load_scene(ARCHIVE / "campus.glb", process=False)
    host, = [name for name in scene.graph.nodes_geometry if f"_{FEATURE}_" in name and name.endswith("_building")]
    tile = host[:7]
    names = (host, f"{tile}_registered_bays", f"{tile}_transom_grilles")
    meshes = {}
    for name in names:
        transform, geometry = scene.graph[name]
        meshes[name] = scene.geometry[geometry].copy().apply_transform(transform).apply_translation(
            origin).apply_transform(world_to_wall())
    return meshes


def depths(mesh, queries):
    triangles = mesh.triangles
    edges = triangles[:, 1:, :][:, :, [0, 2]] - triangles[:, :1, :][:, :, [0, 2]]
    a, b = edges.transpose(1, 0, 2)
    determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    good = abs(determinant) > 1e-10
    triangles, a, b, determinant = triangles[good], a[good], b[good], determinant[good]
    output = []
    for point in queries:
        x, z = (point - triangles[:, 0, [0, 2]]).T
        u = (x * b[:, 1] - z * b[:, 0]) / determinant
        v = (a[:, 0] * z - a[:, 1] * x) / determinant
        hits = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
        y0, y1, y2 = triangles[hits, :, 1].T
        output.append(np.max(y0 + u[hits] * (y1 - y0) + v[hits] * (y2 - y0), initial=-np.inf))
    return np.array(output)


if __name__ == "__main__":
    origin, scale, native_meshes, placements, _ = native()
    old = archive()
    for mesh_set in (native_meshes, old):
        for name, mesh in mesh_set.items():
            print(name, len(mesh.faces), mesh.bounds.round(4).tolist())
    print("placements", len(placements), placements[:3])
    for name, mesh in list(old.items())[1:]:
        print(name)
        for group in mesh.split(only_watertight=False):
            lo, hi = group.bounds
            if 47 <= lo[0] <= 60 and 74.8 <= lo[2] and hi[2] <= 88 and len(group.faces) != 12:
                print(len(group.faces), group.bounds.round(4).tolist())
