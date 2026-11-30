"""Tile-local GLBs and an assembled GLB share exactly the same mesh geometry."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

PALETTE = {
    "asphalt": (88, 89, 89),
    "concrete": (179, 173, 157),
    "pavers": (165, 147, 130),
    "gravel": (150, 143, 129),
    "grass": (108, 143, 83),
    "foliage": (75, 114, 68),
    "bark": (102, 80, 62),
    "water": (83, 139, 144),
    "wood": (133, 107, 81),
    "metal": (117, 125, 126),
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


def store_glb(scene, path):
    raw = scene.export(file_type="glb", include_normals=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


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


def add_local(local_scene, assembled, mesh, name, origin, scene_center):
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Empty or nonfinite mesh {name}")
    if len(mesh.faces) > MAX_TRIANGLES:
        raise ValueError(f"Too many triangles in {name}")
    # Clipped crowns can contain isolated vertices with no defined surface normal.
    mesh.remove_unreferenced_vertices()
    if mesh.visual.kind in ("face", "vertex"):
        # Source palettes use sRGB bytes. glTF COLOR_0 uses linear-light values.
        attr = mesh.visual.kind + "_colors"
        colors = getattr(mesh.visual, attr).copy()
        value = colors[:, :3].astype(float) / 255
        linear = np.where(
            value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4
        )
        colors[:, :3] = np.rint(255 * linear).astype(np.uint8)
        setattr(mesh.visual, attr, colors)
    mesh.apply_translation(-origin)
    local_scene.add_geometry(mesh, node_name=name, geom_name=name)
    transform = np.eye(4)
    transform[:3, 3] = origin - scene_center
    assembled.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
