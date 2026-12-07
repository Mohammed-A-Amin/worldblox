import base64
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest
import trimesh

from worldblox import studio_preview


def payload(place, group):
    root = ET.parse(place)
    parent = next(item for item in root.iter("Item") if item.findtext("Properties/string") == group)
    return {
        item.findtext("Properties/string"): base64.b64decode("".join(
            child.findtext('Properties/string[@name="Value"]') for child in item.findall("Item")
        ))
        for item in parent.findall("Item")
    }


def corners(raw, info):
    tables, offset = [], 0
    for count, (width, dtype) in zip(info["counts"], [(3, "<f4"), (3, "<f4"), (2, "<f4"), (4, "u1")]):
        table = np.frombuffer(raw, dtype, count * width, offset).reshape(-1, width)
        offset += table.nbytes
        tables.append(table)
    faces = np.frombuffer(raw, "<u2", offset=offset).reshape(-1, 3, len(tables))
    return [table[faces[:, :, i]] for i, table in enumerate(tables)]


def test_reflected_textured_mesh_preserves_winding_and_uv(tmp_path, monkeypatch):
    texture = Image.new("RGB", (2, 2))
    texture.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])
    uv = np.array([[0, .1], [.8, .2], [.7, .9], [.2, .7]])
    material = trimesh.visual.material.PBRMaterial(
        name="asymmetric", baseColorTexture=texture, metallicFactor=0, roughnessFactor=1
    )
    mesh = trimesh.Trimesh(vertices=[(0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 1)],
                                          faces=[(0, 1, 2), (0, 2, 3)], process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    transform = trimesh.transformations.rotation_matrix(.4, (0, 1, 0))
    transform[:3, 0] *= -2
    transform[:3, 3] = (4, 1, 2)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="facade", transform=transform)
    source = tmp_path / "model.glb"
    flat = lambda header: header["meshes"][0]["primitives"][0]["attributes"].pop("NORMAL", None)
    source.write_bytes(scene.export(file_type="glb", include_normals=True, tree_postprocessor=flat))
    monkeypatch.setattr(studio_preview, "TRIANGLE_LIMIT", 1)
    place = tmp_path / "result.rbxlx"
    meta = studio_preview.pack(source, place, meters_per_stud=1)
    original = place.read_bytes()
    studio_preview.pack(source, place, meters_per_stud=1)
    assert original == place.read_bytes()
    assert meta["triangles"] == 2
    packed = payload(place, "Geometry")
    expected_xyz = trimesh.transform_points(mesh.vertices, transform)[mesh.faces[:, ::-1]]
    expected_uv = uv[mesh.faces[:, ::-1]].copy()
    expected_uv[:, :, 1] = 1 - expected_uv[:, :, 1]
    indexes = set()
    for info in meta["meshes"]:
        assert info["faces"] == 1
        xyz, normals, texcoords = corners(packed[info["key"]], info)
        xyz += np.asarray(info["center"], dtype=np.float32)
        face_id = np.argmin(np.max(np.abs(xyz - expected_xyz), axis=(1, 2)))
        indexes.add(face_id)
        np.testing.assert_allclose(xyz[0], expected_xyz[face_id], atol=1e-6)
        np.testing.assert_allclose(normals[0], np.broadcast_to(
            studio_preview.normalize(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])), (3, 3)
        ), atol=1e-6)
        np.testing.assert_allclose(texcoords[0], expected_uv[face_id], atol=1e-6)
        assert payload(place, "Images")[info["maps"]["ColorMap"]] == texture.convert("RGBA").tobytes()
    assert indexes == {0, 1}


def test_manifest_places_shared_edges_once_and_checks_source_hash(tmp_path):
    tile = trimesh.creation.box(extents=[2, 1, 1])
    raw = tile.export(file_type="glb")
    inputs = []
    for i in range(2):
        path = tmp_path / f"tile{i}.glb"
        path.write_bytes(raw)
        inputs.append(dict(id=path.stem, glb=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                           translation_in_assembled_m=[2 * i, 0, 0]))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(meters_per_stud=.5, tiles=inputs)))
    place = tmp_path / "pair.rbxlx"
    report = studio_preview.pack(manifest, place, tiles=["tile1", "tile0"])
    assert report["bounds"] == [[-2., -1., -1.], [6., 1., 1.]]
    assert [m["tile"] for m in report["meshes"]] == ["tile0", "tile1"]
    packed = payload(place, "Geometry")
    edges = []
    for info in report["meshes"]:
        xyz = corners(packed[info["key"]], info)[0] + info["center"]
        edges.append(np.unique(xyz[xyz[:, :, 0] == 2], axis=0))
    assert len(edges[0]) == 4
    np.testing.assert_array_equal(*edges)
    (tmp_path / "tile1.glb").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch for tile1"):
        studio_preview.pack(manifest, place, tiles=["tile1"])
