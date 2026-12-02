import hashlib
import json
import struct

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from worldblox.tangent_export import export_textured_glb


def _read_glb(path):
    raw = path.read_bytes()
    json_len = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + json_len])
    data = raw[28 + json_len :]

    def read(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        size = {"VEC3": 3, "VEC4": 4}[accessor["type"]]
        return np.frombuffer(
            data, dtype="<f4", count=accessor["count"] * size, offset=start
        ).reshape(-1, size)

    return doc, read


def _quad(uv):
    mesh = trimesh.Trimesh(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
        faces=[(0, 1, 2), (1, 3, 2)],
        process=False,
    )
    material = PBRMaterial(normalTexture=Image.new("RGB", (2, 2), (128, 128, 255)))
    mesh.visual = TextureVisuals(uv=uv, material=material)
    return mesh


def test_mirrored_frame_and_gltf_v_direction_preserve_source_normals(tmp_path):
    mesh = _quad([(0, 0), (1, 0), (0, 1), (0, 0)])
    smooth = np.array([[0, 0, 1], [0.2, 0, 1], [0, 0.3, 1], [0, 0, 1]], dtype=float)
    smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
    mesh.vertex_normals = smooth
    faces = mesh.faces.copy()
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name="brick", node_name="wall")
    scene.add_geometry(trimesh.creation.box(), geom_name="plain", node_name="roof")
    path = tmp_path / "test.glb"
    digest = export_textured_glb(scene, path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    tree, read = _read_glb(path)
    attrs = {m["name"]: m["primitives"][0]["attributes"] for m in tree["meshes"]}
    assert "TANGENT" not in attrs["plain"]
    n = read(attrs["brick"]["NORMAL"])
    t = read(attrs["brick"]["TANGENT"])
    np.testing.assert_allclose(n, smooth[faces.ravel()], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.sum(n * t[:, :3], axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(t[:, 3], [-1] * 3 + [1] * 3)
    np.testing.assert_allclose(t[0, :3], [1, 0, 0])
    np.testing.assert_allclose(t[4, :3], [0, -1, 0])
    assert len(mesh.vertices) == 4 and not mesh.vertex_attributes
    np.testing.assert_array_equal(mesh.faces, faces)


def test_collapsed_uv_triangle_has_finite_orthogonal_fallback(tmp_path):
    scene = trimesh.Scene(_quad([(0.5, 0.5)] * 4))
    path = tmp_path / "flat.glb"
    export_textured_glb(scene, path)
    tree, read = _read_glb(path)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    frame = read(attr["TANGENT"])
    assert np.isfinite(frame).all()
    np.testing.assert_allclose(np.linalg.norm(frame[:, :3], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(
        np.sum(read(attr["NORMAL"]) * frame[:, :3], axis=1), 0, atol=1e-6
    )
    np.testing.assert_allclose(frame[:, 3], 1)
