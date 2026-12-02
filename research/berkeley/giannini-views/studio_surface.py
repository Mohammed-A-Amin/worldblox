"""Place the guarded photographic surface in campus coordinates and preserve every face across Studio parts."""

import numpy as np
import trimesh
from grade import airborne, intersect, statistics
from reconstruct import CAMPUS, HERE, ROOT, digest, read, write

from worldblox.export import MAX_TRIANGLES, store_glb


def pack(mesh, group, scene):
    expected = []
    for n, start in enumerate(range(0, len(mesh.faces), MAX_TRIANGLES), 1):
        part = trimesh.Trimesh(
            vertices=mesh.vertices.copy(),
            faces=mesh.faces[start : start + MAX_TRIANGLES].copy(),
            process=False,
        )
        part.remove_unreferenced_vertices()
        key = f"{group}-{n}"
        expected.append((key, part.triangles.astype(np.float32)))
        scene.add_geometry(part, node_name=key, geom_name=key)
    return expected


def run():
    study = HERE.parent / "giannini-depth"
    initial = ROOT.parent / "giannini-depth/stereo-gap-guarded.glb"
    if digest(initial) != read(study / "guard-construction.json")["guarded_sha256"]:
        raise ValueError("Changed stereo or sparse source")
    local = read(HERE / "construction.json")
    fit = read(HERE / "toe-fit.json")
    origin = np.array(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    r = np.array(fit["world_refit_rotation"])
    s = fit["world_refit_scale"]
    t = np.array(fit["world_refit_translation"])
    result = trimesh.Scene()
    expected = []
    src = trimesh.load(initial, force="scene")
    for name in sorted(src.graph.nodes_geometry):
        tf, geom = src.graph[name]
        mesh = src.geometry[geom].copy()
        mesh.apply_transform(tf)
        mesh.vertices = s * (mesh.vertices + origin) @ r + t - origin
        expected.extend(pack(mesh, name, result))
    file = ROOT / "giannini-entrance-studio.glb"
    sha = store_glb(result, file)
    new = trimesh.load(file, force="scene", process=False)
    vertices = []
    for name, exact in expected:
        tf, key = new.graph[name]
        np.testing.assert_array_equal(tf, np.eye(4))
        m = new.geometry[key]
        if len(m.faces) > MAX_TRIANGLES:
            raise ValueError("Mesh too large for Studio")
        np.testing.assert_array_equal(m.triangles, exact)
        vertices.append(m.triangles)
    triangles = np.concatenate(vertices)
    local_tri = (triangles + origin - local["world_origin"]) @ np.array(
        local["world_axes"]
    ).T
    grade = {}
    for label in ("primary_lidar", "evaluation_only_lidar"):
        sites = airborne(label, local)
        pred, ambiguous = intersect(local_tri, sites[:, :2])
        grade[label] = dict(
            statistics(sites[:, 2], pred), ambiguous_on_section=ambiguous
        )
    sizes = {name: len(tri) for name, tri in expected}
    write(
        HERE / "studio-surface.json",
        {
            "sha256": sha,
            "asset": str(file),
            "input_surface_sha256": digest(initial),
            "transform_sha256": digest(HERE / "toe-fit.json"),
            "part_faces": sizes,
            "triangles": len(triangles),
            "unchanged_triangle_corner_arrays_after_float32": True,
            "airborne": grade,
            "complete_wall": False,
            "photographic_textures": False,
            "intrinsic_materials_observed": False,
        },
    )
    print(sizes, grade)


if __name__ == "__main__":
    run()
