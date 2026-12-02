"""Export explicit glTF tangent frames for normal-mapped mesh materials."""

import copy
import hashlib
from pathlib import Path

import numpy as np
import trimesh


def _with_tangents(source):
    uv = source.visual.uv
    if uv is None or len(uv) != len(source.vertices):
        raise ValueError("Normal-mapped meshes require a UV coordinate per vertex")
    faces = source.faces
    # Match the attributes actually written to the GLB, including a UV seam
    # collapsing at float32 precision. Compute the derivatives in float64.
    points = source.vertices[faces].astype(np.float32).astype(float)
    # The Trimesh writer flips V from its OBJ-style UV convention into glTF.
    tex = np.asarray(uv, dtype=float)[faces, :2].copy()
    tex[:, :, 1] = 1.0 - tex[:, :, 1]
    if not np.isfinite(tex).all():
        raise ValueError("Normal-mapped meshes require finite UV coordinates")
    tex = tex.astype(np.float32).astype(float)
    du, dv = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
    det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
    e1, e2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    # Magnitude cancels in the orthonormalization. Preserve the determinant's sign.
    sign = np.sign(det)[:, None]
    tx = (dv[:, 1:2] * e1 - du[:, 1:2] * e2) * sign
    ty = (du[:, :1] * e2 - dv[:, :1] * e1) * sign
    normals = np.asarray(source.vertex_normals)[faces].copy()
    lengths = np.linalg.norm(normals, axis=2, keepdims=True)
    if np.any(lengths <= 1e-12) or not np.isfinite(lengths).all():
        raise ValueError("Normal-mapped meshes require finite, nonzero normals")
    normals /= lengths
    tangent = tx[:, None] - normals * (normals * tx[:, None]).sum(axis=2, keepdims=True)
    lengths = np.linalg.norm(tangent, axis=2)
    valid = (np.abs(det[:, None]) > 1e-14) & (lengths > 1e-12)
    # A collapsed UV triangle has no defined texture derivative. Use a stable
    # perpendicular frame there; neighboring faces keep their own UV frames.
    bad = normals[~valid]
    axes = np.eye(3)[np.argmin(np.abs(bad), axis=1)]
    tangent[~valid] = np.cross(axes, bad)
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    handedness = (np.cross(normals, tangent) * ty[:, None]).sum(axis=2)
    frames = np.concatenate(
        (tangent, np.where(valid & (handedness < 0), -1.0, 1.0)[:, :, None]), axis=2
    )
    # One frame per corner also handles mirror seams sharing a position index.
    # Keep the source's shading normals even if its topology was smooth.
    result = source.copy()
    result.unmerge_vertices()
    result.vertex_normals = normals.reshape(-1, 3)
    result.vertex_attributes["_WORLDBLOX_TANGENT"] = frames.reshape(-1, 4).astype(
        np.float32
    )
    return result


def _publish_tangent_semantic(tree):
    for mesh in tree.get("meshes", []):
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            if "_WORLDBLOX_TANGENT" in attrs:
                attrs["TANGENT"] = attrs.pop("_WORLDBLOX_TANGENT")


def export_textured_glb(scene, path):
    """Write a GLB with explicit normal-map frames and return its SHA-256."""
    # Keep cameras, graph transforms, instancing and non-mesh scene content.
    # Only the geometries that need corner-specific tangents get private copies.
    export_scene = copy.copy(scene)
    export_scene.geometry = scene.geometry.copy()
    for name, source in scene.geometry.items():
        if isinstance(source, trimesh.Trimesh):
            mat = getattr(source.visual, "material", None)
            if getattr(mat, "normalTexture", None) is not None:
                export_scene.geometry[name] = _with_tangents(source)
    raw = trimesh.exchange.gltf.export_glb(
        export_scene, include_normals=True, tree_postprocessor=_publish_tangent_semantic
    )
    Path(path).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
