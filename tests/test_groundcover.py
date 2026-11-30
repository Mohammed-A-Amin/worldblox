from types import SimpleNamespace

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from worldblox.grid import Tile
from worldblox.groundcover import apply_groundcover


def test_field_uses_north_up_aerial_image_and_preserves_mesh_geometry():
    tile = Tile(1, 3, (30, 90, 50, 130))
    terrain = trimesh.creation.box()
    photo = Image.fromarray(
        np.array(
            [[[255, 255, 255], [30, 80, 40]], [[30, 80, 40], [255, 255, 255]]],
            dtype=np.uint8,
        )
    )
    terrain.visual = TextureVisuals(material=PBRMaterial(baseColorTexture=photo))
    mesh = trimesh.creation.box(extents=(20, 0.3, 40))
    mesh.apply_translation((40, 12, 110))
    vertices = mesh.vertices.copy()
    faces = mesh.faces.copy()
    assert (
        apply_groundcover(mesh, tile, terrain, "grass", SimpleNamespace(provenance={}))
        is mesh
    )
    assert mesh.visual.kind != "texture"
    assert (
        apply_groundcover(
            mesh, tile, terrain, "concrete", SimpleNamespace(provenance={"naip": {}})
        )
        is mesh
    )
    assert mesh.visual.kind != "texture"
    mapped = apply_groundcover(
        mesh, tile, terrain, "grass", SimpleNamespace(provenance={"naip": {}})
    )
    np.testing.assert_array_equal(mapped.vertices, vertices)
    np.testing.assert_array_equal(mapped.faces, faces)
    np.testing.assert_array_equal(mapped.visual.uv[:, 0], vertices[:, 0] == 50)
    np.testing.assert_array_equal(mapped.visual.uv[:, 1], vertices[:, 2] == 90)
    assert mapped.visual.material is terrain.visual.material
