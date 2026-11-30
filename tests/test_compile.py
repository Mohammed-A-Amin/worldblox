from shapely import STRtree

import numpy as np
from shapely.geometry import box

from worldblox.build import compile_region, place_features
from worldblox.buildings import DEFAULT_POLICY
from worldblox.grid import Grid
from worldblox.mapdata import Scenery
from worldblox.verify import verify


def test_agreed_grid_and_dateline_round_trip():
    grid = Grid()
    assert (grid.cols, grid.rows) == (11, 6)
    assert 1565 < grid.width < 1567 and 809 < grid.height < 811
    g = Grid((179.9999, 0, -179.9999, 0.0002))
    x, z = g.project(-179.99995, 0.0001)
    np.testing.assert_allclose(g.lonlat(x, z), [-179.99995, 0.0001], atol=1e-9)


def test_building_spanning_tiles_has_one_owner():
    g = Grid()
    p = box(-10, 60, 200, 230)
    groups = place_features([("way1", p, {})], g)
    owners = [f for group in groups.values() for f in group]
    assert len(owners) == 1 and owners[0][3]
    assert owners[0][1][0].equals(box(0, 60, 200, 230))


def test_complete_small_build_roundtrip(tmp_path):
    g = Grid((-122.264, 37.8700, -122.2637, 37.8703), tile_size=20)

    class Survey:
        provenance = {"naip": "synthetic photograph fixture"}

        def ground(self, x, z):
            return 20 + 0.02 * np.asarray(x) + 0.01 * np.asarray(z)

        def surface(self, x, z):
            return self.ground(x, z) + 6

        def color(self, x, z):
            return np.broadcast_to([90, 96, 95], np.shape(x) + (3,))

        def nir(self, x, z):
            return np.zeros(np.asarray(x).shape)

    features = [("way1", box(4, 6, 23, 26), {"building": "yes", "height": "6"})]
    out = tmp_path / "test"
    result = compile_region(
        g,
        Survey(),
        features,
        Scenery([], STRtree([]), g.polygon),
        {},
        out,
        DEFAULT_POLICY,
    )
    assert len(result["tiles"]) == 4
    import trimesh

    np.testing.assert_allclose(
        trimesh.load(out / "scale-28m.glb", force="mesh").extents[0] / 0.28, 100
    )
    assert (out / "place_tiles.luau").read_text().count(" = CFrame.new(") == 4
    info = verify(out)
    assert info["shared_terrain_edges_checked"] == 4
    assert info["unique_building_features"] == 1
