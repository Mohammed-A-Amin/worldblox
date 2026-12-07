from types import SimpleNamespace

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from worldblox.grid import Tile
from worldblox.groundcover import apply_groundcover
from worldblox.terrain import detail_ground_texture, terrain_mesh


def test_ground_detail_preserves_nonvegetated_tiles_and_repeats_deterministically():
    bounds = (100, 200, 112, 212)
    image = Image.new("RGB", (20, 20), (62, 88, 46))
    survey = SimpleNamespace(
        provenance={"naip": {}},
        color=lambda x, z: np.broadcast_to((62, 88, 46), (*x.shape, 3)),
        nir=lambda x, z: np.full_like(x, 70),
    )
    assert detail_ground_texture(image, bounds, survey) is image
    survey.nir = lambda x, z: np.full_like(x, 160)
    detailed = detail_ground_texture(image, bounds, survey)
    assert detailed.size == (60, 60)
    assert np.asarray(detailed).std(axis=(0, 1)).min() > 1
    np.testing.assert_array_equal(detailed, detail_ground_texture(image, bounds, survey))


def test_native_ground_detail_retains_mapped_texture_without_aerial_evidence():
    tile = Tile(0, 0, (0, 0, 12, 12))
    color = (120, 132, 96)
    survey = SimpleNamespace(
        provenance={},
        ground=lambda x, z: np.zeros_like(x),
        terrain_color=lambda x, z: np.broadcast_to(color, (len(x), 3)),
    )

    mesh, _ = terrain_mesh(tile, survey, ground_detail=True)

    material = mesh.visual.material
    assert material.name == f"mapped_ground_{tile.key}"
    assert material.baseColorTexture.size == (20, 20)
    np.testing.assert_array_equal(
        np.asarray(material.baseColorTexture), np.broadcast_to(color, (20, 20, 3))
    )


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


def test_groundcover_tracks_exported_facets_across_tile_border_with_hole():
    import shapely
    from shapely.geometry import box

    from worldblox.experiment import mesh_heights
    from worldblox.export import MAX_TRIANGLES
    from worldblox.mapdata import Feature, Scenery, build_scenery
    from worldblox.terrain import TerrainFaces

    # Shared border follows a ridge with a changing pitch along its length.
    region = box(0, 0, 24, 12)
    lawn = region.difference(box(1, 1, 3, 3))
    scenes = [
        ("grass", {"landuse": "meadow"}, 0.04),
        ("gravel", {"leisure": "pitch"}, 0.13),
    ]
    survey = SimpleNamespace(ground=lambda x, z: np.zeros_like(x))
    for material, tags, clearance in scenes:
        feature = Feature("field", "area", material, lawn, tags)
        scene = Scenery([feature], shapely.STRtree([lawn]), region)
        borders = []
        for index in range(2):
            west = index * 12
            bounds = (west, 0, west + 12, 12)
            x, z = np.meshgrid(np.arange(west, west + 13, 4), np.arange(0, 13, 4))
            y = (12 - abs(x - 12)) * (1 + z / 10) + ((x + z) % 7)
            mesh = dict(build_scenery(scene, box(*bounds), survey, y))[material]
            assert mesh.is_volume and len(mesh.faces) < MAX_TRIANGLES
            qx, qz = np.meshgrid(
                np.arange(west + 0.1, west + 12, 0.8), np.arange(0.1, 12, 0.8)
            )
            xy = np.column_stack((qx.ravel(), qz.ravel()))
            inside = shapely.contains_xy(lawn, *xy.T)
            hits = mesh_heights(mesh, xy)
            assert np.array_equal(np.isfinite(hits), inside)
            np.testing.assert_allclose(
                hits[inside],
                TerrainFaces(bounds, y).height(xy[inside]) + clearance,
                atol=1e-6,
            )
            borders.append(
                mesh_heights(mesh, np.column_stack((np.full(11, 12), np.arange(1, 12))))
            )
        np.testing.assert_allclose(*borders, atol=1e-6)
