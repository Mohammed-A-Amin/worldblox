import importlib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import trimesh


@pytest.fixture
def landmarks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"))
    return importlib.import_module("native_landmarks")


def test_wheeler_masks_only_aligned_south_frontage(landmarks):
    origin = [200, 70, 300]
    receipt = {"wheeler_south_wall": {
        "door_east_south_m": [208, 296],
        "limits_m": [-6, 6],
        "outward": [0, 1],
        "tangent": [1, 0],
    }}

    def wall(name, edge, feature=landmarks.WHEELER):
        return {"id": name, "feature": feature, "assembly_edge_m": edge}

    walls = [
        wall("front", [[13.98, -4], [2.02, -4]]),
        wall("other-normal", [[2.02, -4], [13.98, -4]]),
        wall("other-floorplan", [[13.98, -4.11], [2.02, -4.11]]),
        wall("other-span", [[21.01, -4], [14.05, -4]]),
        wall("other-building", [[13.98, -4], [2.02, -4]], landmarks.SOUTH_HALL),
    ]
    assert landmarks.wheeler_south_wall_ids(walls, receipt, origin) == {"front"}


def test_native_resize_keeps_uvs_other_material_maps_and_source_image(landmarks):
    base = Image.new("RGBA", (2048, 1024), color=(12, 34, 56, 255))
    orm = Image.new("RGB", (8, 8), color=(255, 104, 0))
    material = trimesh.visual.material.PBRMaterial(
        name="masonry", baseColorTexture=base, metallicRoughnessTexture=orm,
    )
    mesh = trimesh.creation.box()
    uv = np.linspace(0, 1, 24).reshape(-1, 2)[:len(mesh.vertices)]
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    scene = trimesh.Scene(mesh)
    records = landmarks.resize_for_native_images(scene)
    assert records == [{
        "material": "masonry", "channel": "baseColorTexture",
        "source_size_px": (2048, 1024), "native_size_px": (1024, 512),
    }]
    np.testing.assert_array_equal(mesh.visual.uv, uv)
    assert material.baseColorTexture.getpixel((0, 0)) == (12, 34, 56, 255)
    assert base.size == (2048, 1024)
    assert material.metallicRoughnessTexture is orm


def test_wheeler_door_replacement_preserves_other_entrance(landmarks):
    origin = np.array([120, 79, 334])
    door = np.array([142, 305])
    near = trimesh.creation.box()
    near.apply_translation([22, 0, -29])
    far = trimesh.creation.box()
    far.apply_translation([3, 2, 8])
    scene = trimesh.Scene()
    node = "r03_c04_r7981332_0_mapped_doors"
    scene.add_geometry(trimesh.util.concatenate([near, far]), node_name=node)
    [(actual, transform, retained, removed)] = landmarks.trim_replaced_door(
        scene, "r03_c04_r7981332_", door, origin,
    )
    assert actual == node
    np.testing.assert_array_equal(transform, np.eye(4))
    np.testing.assert_array_equal(retained.triangles, far.triangles)
    assert removed == 12
