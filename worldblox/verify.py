"""Read back the actual exported scene and tile geometry and check assembly, scale, and seams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from .seams import profiles, compare
from .export import MAX_TRIANGLES, write_json


def verify(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    scene = trimesh.load(path / manifest["assembly"], force="scene", process=False)
    with (path / manifest["assembly"]).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["assembly_sha256"]:
            raise ValueError("Assembly hash mismatch")
    def read_tile(t):
        tile_path = path / t["glb"]
        with tile_path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != t["sha256"]:
                raise ValueError(f"Hash mismatch: {t['id']}")
        return trimesh.load(tile_path, force="scene", process=False)

    return verify_scenes(path, manifest, scene, read_tile)


def verify_live_scene(path, manifest, scene):
    groups = {}
    for node in scene.graph.nodes_geometry:
        row, column, _ = node.split("_", 2)
        tile = f"{row}_{column}"
        groups.setdefault(tile, []).append(node)

    def local_tile(tile):
        local = trimesh.Scene()
        for node in groups.get(tile["id"], ()):
            _, key = scene.graph[node]
            local.geometry[key] = scene.geometry[key]
            local.graph.update(frame_to=node, geometry=key, matrix=np.eye(4))
        return local

    return verify_scenes(path, manifest, scene, local_tile, source="in-memory compiler mesh")


def verify_scenes(path, manifest, scene, read_tile, *, source="reloaded GLB"):
    height_grids = {}
    edges = {}
    path_area = path_gap = 0.0
    edges_with_paths = 0
    names = set()
    geometry_count = triangles = 0
    crossing = 0
    defects = []
    for t in manifest["tiles"]:
        local = read_tile(t)
        edges[t["id"]] = profiles(local, t)
        tx = np.asarray(t["translation_in_assembled_m"])
        height_grids[t["id"]] = np.load(path / "terrain" / (t["id"] + ".npy"))
        for node in local.graph.nodes_geometry:
            if node in names or node not in scene.graph.nodes_geometry:
                raise ValueError(f"Duplicate or missing assembly node: {node}")
            names.add(node)
            lt, lg = local.graph[node]
            at, ag = scene.graph[node]
            m = local.geometry[lg]
            am = scene.geometry[ag]
            if (
                not np.array_equal(m.vertices, am.vertices)
                or not np.array_equal(m.faces, am.faces)
                or not np.allclose(at[:3, 3], lt[:3, 3] + tx, atol=0.0001, rtol=0)
                or not np.allclose(at[:3, :3], lt[:3, :3], atol=1e-8, rtol=0)
            ):
                raise ValueError("Tile and assembled geometry disagree for " + node)
            count = len(m.faces)
            if count < 1 or count > MAX_TRIANGLES or not np.isfinite(m.vertices).all():
                raise ValueError("Mesh violates export bounds: " + node)
            if not m.is_watertight:
                # UV seams and hard normals can both split a physically shared edge.
                m = m.copy()
                m.merge_vertices(merge_tex=True, merge_norm=True)
            if not m.is_watertight or not m.is_winding_consistent:
                defects.append(node)
            geometry_count += 1
            triangles += count
    if names != set(scene.graph.nodes_geometry):
        raise ValueError("Assembly has additional nodes")
    np.testing.assert_allclose(
        scene.extents[[0, 2]],
        [manifest["width_m"], manifest["height_m"]],
        atol=0.002,
        rtol=0,
    )
    for r in range(manifest["rows"]):
        for c in range(manifest["columns"]):
            current = f"r{r:02d}_c{c:02d}"
            y = height_grids[current]
            for rr, cc, forward, back in ((r - 1, c, "S", "N"), (r, c - 1, "E", "W")):
                if rr < 0 or cc < 0:
                    continue
                area, gap = compare(
                    edges[f"r{rr:02d}_c{cc:02d}"], forward, edges[current], back
                )
                path_area += area
                path_gap += gap
                edges_with_paths += int(area > 0)
            if r:
                np.testing.assert_array_equal(
                    height_grids[f"r{r - 1:02d}_c{c:02d}"][-1, :], y[0, :]
                )
                crossing += 1
            if c:
                np.testing.assert_array_equal(
                    height_grids[f"r{r:02d}_c{c - 1:02d}"][:, -1], y[:, 0]
                )
                crossing += 1
    ids = [f["id"] for f in manifest["features"]]
    if (
        len(set(ids)) != len(ids)
        or len(height_grids) != manifest["rows"] * manifest["columns"]
    ):
        raise ValueError("Duplicate features or missing tiles")
    report = {
        "tiles": len(height_grids),
        "shared_terrain_edges_checked": crossing,
        "shared_edges_with_paved_surfaces": edges_with_paths,
        "paved_surface_seam_area_m2": path_area,
        "paved_surface_unmatched_seam_area_m2": path_gap,
        "unique_building_features": len(ids),
        "reloaded_meshes": geometry_count,
        "triangles": triangles,
        "physical_extents_m": scene.extents.tolist(),
        "meshes_with_topology_defects": defects,
        "geometry_source": source,
        "studio_import": "requires local Roblox Studio inspection",
    }
    write_json(path / "verification.json", report)
    if defects:
        raise ValueError(
            f"{len(defects)} meshes have topology defects; see verification.json"
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(verify(p.parse_args().directory), indent=2))
