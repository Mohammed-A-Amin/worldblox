"""Tile-local GLBs and an assembled GLB share exactly the same mesh geometry."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

PALETTE = {
    "paint_white": (232, 231, 217),
    "paint_yellow": (231, 189, 59),
    "asphalt": (88, 89, 89),
    "concrete": (179, 173, 157),
    "pavers": (165, 147, 130),
    "gravel": (150, 143, 129),
    "grass": (108, 143, 83),
    "foliage": (75, 114, 68),
    "bark": (102, 80, 62),
    "water": (83, 139, 144),
    "wood": (133, 107, 81),
    "wood-deck": (133, 107, 81),
    "metal": (117, 125, 126),
    "signal_housing": (38, 40, 42),
    "signal_red": (226, 55, 45),
    "signal_amber": (240, 178, 40),
    "signal_green": (50, 196, 120),
    "screen_blue": (64, 128, 214),
    "screen_pink": (214, 82, 140),
    "subway_green": (34, 150, 84),
}
MAX_TRIANGLES = 20000


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item)}")

    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, default=convert, allow_nan=False)
        + "\n"
    )


def uses_flat_normals(name):
    return "_special-stadium-" in name or name.endswith(("_building", "_mapped_doors", "_surveyed_wall_bands")) or bool(
        re.fullmatch(r"r\d+_c\d+_(concrete|brick|asphalt|pavers|wall|retained_soil|stone_column|paint_white|paint_yellow)_\d+", name)
    )


def store_glb(scene, path):
    def planar_normals(tree):
        # Missing NORMAL requests face normals in glTF. Preserve smooth terrain and crowns.
        for mesh in tree["meshes"]:
            if uses_flat_normals(mesh.get("name", "")):
                for primitive in mesh["primitives"]:
                    primitive["attributes"].pop("NORMAL", None)

    raw = scene.export(file_type="glb", include_normals=True, tree_postprocessor=planar_normals)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def mesh_snapshot(scene):
    """Prepare generated meshes at the same precision as the shipped Studio geometry."""
    staged = trimesh.Scene(base_frame=scene.graph.base_frame)
    for key, mesh in scene.geometry.items():
        kwargs = {}
        if not uses_flat_normals(key):
            kwargs["vertex_normals"] = trimesh.util.unitize(mesh.vertex_normals).astype("<f4")
        if mesh.visual.kind in ("vertex", "face"):
            kwargs["vertex_colors"] = mesh.visual.vertex_colors.copy()
        elif mesh.visual.kind == "texture":
            visual = mesh.visual
            uv = visual.uv
            if uv is not None:
                # Preserve the texture-origin conversion and precision of existing places.
                encoded = uv[:, :2].astype("<f4")
                encoded[:, 1] = (1.0 - uv[:, 1]).astype("<f4")
                encoded[:, 1] = 1.0 - encoded[:, 1]
                uv = encoded
            material = visual.material
            if hasattr(material, "to_pbr"):
                material = material.to_pbr()
            kwargs["visual"] = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
            if "color" in visual.vertex_attributes:
                kwargs["visual"].vertex_attributes["color"] = visual.vertex_attributes["color"].copy()
        staged.geometry[key] = trimesh.Trimesh(
            vertices=mesh.vertices.astype("<f4"), faces=mesh.faces.copy(),
            process=False, **kwargs,
        )
    # Keep the established downstream traversal order for ties between shell pieces.
    for node in reversed(list(scene.graph.nodes_geometry)):
        transform, key = scene.graph[node]
        staged.graph.update(frame_to=node, matrix=transform.copy(), geometry=key)
    return staged


def contract_edges(vertices, faces, edges):
    """Collapse each connected group of selected edges and drop its collapsed triangles."""
    labels = trimesh.graph.connected_component_labels(edges, node_count=len(vertices))
    _, representatives, remap = np.unique(labels, return_index=True, return_inverse=True)
    triangles = remap[faces]
    a, b, c = triangles.T
    return vertices[representatives], triangles[(a != b) & (b != c) & (c != a)]


def individual_meshes(mesh):
    if len(mesh.faces) <= MAX_TRIANGLES:
        yield mesh
        return
    # Keep solids intact when a mesh contains many independent crowns or road fragments.
    for component in mesh.split(only_watertight=False):
        if len(component.faces) > MAX_TRIANGLES:
            raise ValueError(
                f"Connected mesh exceeds Studio limit ({len(component.faces)} faces)"
            )
        yield component


def scenery_groups(items):
    groups = defaultdict(list)
    for material, mesh in items:
        if mesh is None or not len(mesh.faces):
            continue
        if mesh.visual.kind is None:
            mesh.visual.vertex_colors = [*PALETTE.get(material, (160, 159, 148)), 255]
        groups[material].extend(individual_meshes(mesh))
    for material, meshes in sorted(groups.items()):
        batch, size = [], 0
        for mesh in meshes:
            if batch and size + len(mesh.faces) > MAX_TRIANGLES:
                yield material, trimesh.util.concatenate(batch)
                batch, size = [], 0
            batch.append(mesh)
            size += len(mesh.faces)
        if batch:
            yield material, trimesh.util.concatenate(batch)


def linear_colors(colors):
    """Encode sRGB palette bytes in the linear-light space used by glTF COLOR_0."""
    colors = np.asarray(colors, dtype=np.uint8).copy()
    value = colors[:, :3].astype(float) / 255
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    colors[:, :3] = np.rint(255 * linear).astype(np.uint8)
    return colors


def split_corner_colors(mesh, rgba):
    """Give shared corners separate color indices where adjoining faces differ."""
    rgba = np.broadcast_to(rgba, (len(mesh.faces), 3, 4))
    keys = np.column_stack((mesh.faces.ravel(), rgba.reshape(-1, 4)))
    unique, indices = np.unique(keys, axis=0, return_inverse=True)
    return trimesh.Trimesh(mesh.vertices[unique[:, 0]], indices.reshape(-1, 3),
                           vertex_colors=unique[:, 1:].astype(np.uint8), process=False)


def add_local(local_scene, assembled, mesh, name, origin, scene_center):
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Empty or nonfinite mesh {name}")
    if len(mesh.faces) > MAX_TRIANGLES:
        raise ValueError(f"Too many triangles in {name}")
    # Clipped crowns can contain isolated vertices with no defined surface normal.
    mesh.remove_unreferenced_vertices()
    if mesh.visual.kind == "face" and name.endswith("_building"):
        mesh = split_corner_colors(mesh, mesh.visual.face_colors[:, None, :])
    if mesh.visual.kind in ("face", "vertex"):
        attr = mesh.visual.kind + "_colors"
        setattr(mesh.visual, attr, linear_colors(getattr(mesh.visual, attr)))
    mesh.apply_translation(-origin)
    local_scene.add_geometry(mesh, node_name=name, geom_name=name)
    transform = np.eye(4)
    transform[:3, 3] = origin - scene_center
    assembled.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
