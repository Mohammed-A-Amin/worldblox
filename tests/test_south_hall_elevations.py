from collections import Counter
from io import BytesIO

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from worldblox.grid import Grid
from worldblox.south_hall_elevations import build_elevations


@pytest.fixture(scope="module")
def elevations():
    # OSM way 24024509 has short returns on the west and incidental vertices along the east.
    ring = [
        (-122.2585155, 37.8715582),
        (-122.2586933, 37.8715179),
        (-122.258661, 37.8714292),
        (-122.2586736, 37.8714263),
        (-122.2586321, 37.8713123),
        (-122.258595, 37.8712106),
        (-122.2585819, 37.8712135),
        (-122.2585494, 37.8711241),
        (-122.2583721, 37.8711643),
        (-122.2584228, 37.8713012),
        (-122.2584424, 37.8713574),
        (-122.2584664, 37.8714235),
    ]
    grid = Grid()
    poly = Polygon([grid.project(*xy) for xy in ring])
    result, metadata = build_elevations(grid, poly, 92.52558899)
    scene = trimesh.Scene(dict(result))
    exported = trimesh.load(
        BytesIO(scene.export(file_type="glb")), file_type="glb", force="scene"
    )
    return exported, metadata, poly


def test_all_four_elevations_survive_export_with_budget(elevations):
    scene, meta, _ = elevations
    assert all(
        len(m.faces) < 20000 and np.isfinite(m.vertices).all()
        for m in scene.geometry.values()
    )
    counts = Counter((o["face"], o["kind"]) for o in meta["openings"])
    assert counts["west", "upper"] == 13
    assert counts["west", "door"] == 1
    assert counts["north", "upper"] == counts["south", "upper"] == 5
    # These counts exclude the 12 openings already emitted by the registered east-wall model.
    assert counts["east", "upper"] == 5 and counts["east", "lower"] == 5
    for opening in meta["openings"]:
        assert opening["evidence"] and len(opening["outline_xyz_m"]) >= 4
    assert any("cornice_brackets" in name for name in scene.geometry)


def test_grade_level_apertures_expose_recessed_glazing_on_every_side(elevations):
    scene, meta, poly = elevations
    glass = trimesh.util.concatenate(
        [m for n, m in scene.geometry.items() if n.startswith("elevations_glazing_")]
    )
    stone = trimesh.util.concatenate(
        [m for n, m in scene.geometry.items() if n.startswith("elevations_base_stone_")]
    )
    ring = np.asarray(poly.exterior.coords)
    for face in ("east", "west", "north", "south"):
        o = next(
            o for o in meta["openings"] if o["face"] == face and o["kind"] == "base"
        )
        outline = np.array(o["outline_xyz_m"])
        tangent = (outline[1] - outline[0])[[0, 2]]
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        center = np.array(o["center_east_south_m"])
        if (center - ring.mean(axis=0)) @ normal < 0:
            normal *= -1
        y = o["sill_navd88_m"] + 1.15
        ray = np.array([[normal[0], 0, normal[1]]])
        origin = [[center[0] + normal[0], y, center[1] + normal[1]]]
        g, _, _ = glass.ray.intersects_location(origin, -ray)
        assert np.linalg.norm(g - origin, axis=1).min() == pytest.approx(
            1.10, abs=0.002
        )
        h, _, _ = stone.ray.intersects_location(origin, -ray)
        assert all(np.linalg.norm(h - origin, axis=1) > 1.25)


def test_molding_stacks_join_at_wall_corners_after_glb_quantization(elevations):
    scene, _, _ = elevations
    mesh = scene.geometry["elevations_courses_0"].copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert len(mesh.split()) == 4
    assert mesh.is_volume
