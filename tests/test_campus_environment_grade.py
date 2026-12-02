import json
from hashlib import sha256
from typing import ClassVar

import numpy as np
import pytest
import trimesh
from shapely import Point, STRtree, box

from worldblox import campus_environment_grade as env
from worldblox.grid import Grid
from worldblox.mapdata import Feature, Scenery


class Survey:
    provenance: ClassVar[dict] = {"snapshot_sha256": "fixed"}

    def ground(self, x, z):
        return np.full_like(x, 102.0)

    def reference_ground(self, x, z):
        return np.full_like(x, np.nan)

    reference_surface = reference_ground

    def color(self, x, z):
        return np.zeros((len(x), 3))

    def nir(self, x, z):
        return None


def test_grade_uses_exact_overlay_transforms_checks_water_and_shared_tree_centers(
    tmp_path, monkeypatch
):
    grid = Grid((0, 0, 0.00017, 0.00007), 10)
    # Buffered mapped tree overlaps both tiles, but its center belongs only to the eastern tile.
    tree = Feature("n1", "tree", "", Point(10, 4), {})
    creek = Feature("w1", "waterway", "water", box(13.7, 3, 14.0, 3.9), {})
    scenery = Scenery(
        [tree, creek], STRtree([tree.geometry.buffer(8), creek.geometry]), grid.polygon
    )
    monkeypatch.setattr(env, "prepare_survey", lambda *a, **kw: Survey())
    monkeypatch.setattr(env, "pinned_scenery", lambda *a: scenery)
    scene = trimesh.Scene()
    origin = np.array([3.0, 100.0, 2.0])
    for tile in grid.tiles():
        x0, z0, x1, z1 = tile.bounds
        ground = trimesh.creation.box(extents=[x1 - x0, 1, z1 - z0])
        center = np.array([(x0 + x1) / 2, 101.5, (z0 + z1) / 2]) - origin
        scene.add_geometry(
            ground,
            node_name=tile.key + "_ground",
            transform=trimesh.transformations.translation_matrix(center),
        )

    path = tmp_path / "campus.glb"
    scene.export(path)
    entries = [{"id": t.key, "bounds_east_south_m": t.bounds} for t in grid.tiles()]
    manifest = {
        "assembly": path.name,
        "assembly_sha256": sha256(path.read_bytes()).hexdigest(),
        "assembled_origin_east_up_south_m": origin.tolist(),
        "bounds_wsen": grid.bounds,
        "tile_size_m": 10,
        "tiles": entries,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "sources.json").write_text(
        json.dumps(
            {
                "survey": Survey.provenance,
                "map": {"responses_sha256": {"source": "hash"}},
            }
        )
    )
    base = env.grade_environment(tmp_path)
    assert base["totals"]["terrain"]["input_ground_consistency"][
        "p90_absolute_m"
    ] == pytest.approx(0)
    assert base["totals"]["terrain"]["independent_ground"]["median_absolute_m"] is None
    canopy = base["totals"]["vegetation"]
    assert (
        canopy["mapped_tree_centers"] == 1
        and canopy["tall_green_proxy_coverage"] is None
    )
    assert base["tiles"]["r00_c00"]["vegetation"]["mapped_tree_centers"] == 0
    assert base["tiles"]["r00_c01"]["water"]["mapped_positions"] == 1
    assert base["totals"]["water"]["exported_water_hits"] == 0
    assert base["tiles"]["r00_c00"]["walking_view"]["eye_east_up_south_m"][
        1
    ] == pytest.approx(103.65)

    scene.apply_translation([0, 5, 0])
    overlay = tmp_path / "overlay.glb"
    scene.export(overlay)
    moved = env.grade_environment(tmp_path, assembly=overlay)
    assert moved["assembly_sha256"] != base["assembly_sha256"]
    assert moved["totals"]["terrain"]["input_ground_consistency"][
        "median_signed_m"
    ] == pytest.approx(5)
    path.write_bytes(overlay.read_bytes())
    with pytest.raises(ValueError, match="differs from its manifest"):
        env.grade_environment(tmp_path)


def test_groundcover_measures_embedded_uvs_and_buried_pitch_with_narrow_meadow():
    from PIL import Image

    from worldblox.grid import Tile
    from worldblox.groundcover_grade import grade_groundcover, summarize_groundcover

    class Aerial:
        provenance: ClassVar[dict] = {"naip": {"sha256": "fixed"}}

        def color(self, x, z):
            return np.column_stack((np.where(x < 2, 200, 30), 0 * x + 60, 0 * z + 30))

    tile = Tile(0, 0, (0, 0, 4, 4))
    pitch = Feature("p", "area", "grass", box(0, 0, 4, 3.5), {"leisure": "pitch"})
    meadow = Feature("m", "area", "grass", box(0, 3.6, 1, 4), {"landuse": "meadow"})
    scenery = Scenery(
        [pitch, meadow], STRtree([pitch.geometry, meadow.geometry]), tile.polygon
    )
    top = trimesh.Trimesh(
        vertices=[[0, 1, 0], [4, 1, 0], [4, 1, 4], [0, 1, 4]],
        faces=[[0, 2, 1], [0, 3, 2]],
        process=False,
    )
    ground = top.copy()
    ground.apply_translation((0, 0.1, 0))
    image = Image.fromarray(np.array([[[200, 60, 30], [30, 60, 30]]], dtype="uint8"))
    top.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]]),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=image),
    )
    scene = trimesh.Scene()
    scene.add_geometry(top, node_name=tile.key + "_grass_0")
    samples = np.array([[1.0, 2.0], [3.0, 2.0], [2.0, 3.7]])

    def inspect():
        return summarize_groundcover(
            *grade_groundcover(
                scenery, tile, samples, scene, ground, np.zeros(3), Aerial()
            )
        )

    report = inspect()
    assert report["mapped_positions"] == report["material_hits"] == 3
    assert report["at_or_above_ground"] == 0
    assert (
        report["grass_material_horizontal_extent"]["exported_outside_mapped_grass"] == 1
    )
    assert report["by_mapped_use"]["meadow"]["mapped_positions"] == 1
    assert report["median_texture_rgb_mae_0_255"] == 0
    top.visual.uv[:, 0] = 1 - top.visual.uv[:, 0]
    assert inspect()["median_texture_rgb_mae_0_255"] == pytest.approx(170 / 3)
