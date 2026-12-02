from io import BytesIO

import numpy as np
import trimesh

from worldblox.facades import apply_facade
from worldblox.grid import Grid


class FlatGround:
    def ground(self, x, z):
        return np.asarray(x) * 0 + 93.0


def test_registered_landmark_exports_photo_openings_as_solid_mesh():
    original = [("building", trimesh.creation.box())]
    chunks, meta = apply_facade("w24024509", Grid(), FlatGround(), original, {})
    scene = trimesh.Scene(dict(chunks))
    loaded = trimesh.load(BytesIO(scene.export(file_type="glb")), file_type="glb")
    assert meta["facade_openings"] == 12
    openings = [
        m for k, m in loaded.geometry.items() if k.startswith("observed_openings")
    ]
    # A hard surface normal duplicates vertices in glTF. Weld by position to inspect solids.
    for mesh in openings:
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
    assert sum(len(m.split()) for m in openings) == 2 * meta["facade_openings"]
    for mesh in openings:
        assert mesh.is_volume and np.isfinite(mesh.vertices).all()
        assert mesh.bounds[0, 1] > 93
    panel = loaded.geometry["observed_masonry"]
    panel.merge_vertices(merge_tex=True, merge_norm=True)
    assert panel.is_volume
    assert panel.visual.material.baseColorTexture.size == (1024, 512)
    assert 120 < meta["facade_textured_m2"] < 250
    assert meta["facade_evidence"]["independent_photo_groups"] == 1


def test_missing_photo_observations_leave_inputs_intact():
    chunks = [("building", trimesh.creation.box())]
    meta = {"facade": "exterior shell"}
    result, details = apply_facade("w123", Grid(), FlatGround(), chunks, meta)
    assert result is chunks
    assert details is meta


def test_oblique_rays_find_projecting_piers_open_arch_and_stepped_flights():
    grid = Grid()
    chunks, meta = apply_facade("w24024509", grid, FlatGround(), [], {})
    parts = dict(chunks)
    reference = meta["portico"]["points_m"]
    from worldblox.facades import _registry

    data = _registry()["w24024509"]
    origin = np.array(grid.project(*data["axis_origin_lonlat"]))
    axis = np.array(grid.project(*data["axis_positive_lonlat"])) - origin
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])

    def depth_at(mesh, station, height):
        xy = origin + station * axis + 15 * normal
        hits, _, _ = mesh.ray.intersects_location(
            [[xy[0], 93 + height, xy[1]]], [[-normal[0], 0, -normal[1]]]
        )
        return (hits[:, [0, 2]] - origin) @ normal

    porch = trimesh.util.concatenate(
        [m for key, m in chunks if key.startswith("portico_")]
    )
    for point in data["portico"]["check_points_m"].values():
        station, height, depth = point
        assert abs(max(depth_at(porch, station, height)) - depth) < 0.15
    assert len(depth_at(porch, 0, 6)) == 0
    assert max(depth_at(porch, 0, 8.85)) > 3
    for side in ("left", "right"):
        stairs = parts["portico_stairs_" + side].copy()
        stairs.merge_vertices(merge_tex=True, merge_norm=True)
        assert stairs.is_volume
        assert len(np.unique(stairs.vertices[:, 1].round(3))) > 5
    assert reference["landing_front_left"][2] > 6
