from shapely import STRtree

import numpy as np
from shapely.geometry import box

from worldblox.build import compile_region, place_features
from worldblox.buildings import DEFAULT_POLICY
from worldblox.grid import Grid
from worldblox.mapdata import Scenery
from worldblox.export import mesh_snapshot
from worldblox.studio_preview import pack_compiled_region
from worldblox.verify import verify, verify_live_scene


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


def test_complete_small_build_roundtrip(tmp_path, monkeypatch):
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

    def prohibited_export(*_):
        raise AssertionError("The native path must not call the GLB writer")

    monkeypatch.setattr("worldblox.build.store_glb", prohibited_export)
    native = tmp_path / "native"
    staged = []
    manifest = compile_region(g, Survey(), features, Scenery([], STRtree([]), g.polygon),
                              {}, native, DEFAULT_POLICY, write_glb=False, scene_sink=staged.append)
    scene = mesh_snapshot(staged.pop())
    native_info = verify_live_scene(native, manifest, scene)
    assert native_info["shared_terrain_edges_checked"] == info["shared_terrain_edges_checked"]
    assert native_info["triangles"] == info["triangles"]
    place = native / "Native.rbxlx"
    meta = pack_compiled_region(scene, place, "synthetic")
    assert meta["triangles"] == info["triangles"]
    assert place.is_file() and not list(native.rglob("*.glb"))


def test_brick_plaza_material_continues_across_tile_seam(tmp_path):
    import json
    import trimesh
    from worldblox.mapdata import Feature
    from worldblox.brick import REPEAT_M

    grid = Grid((0, 0, .00032, .00014), tile_size=19)

    class Survey:
        provenance = {"naip": "synthetic brick paving"}

        def ground(self, x, z):
            return np.zeros_like(x, dtype=float) + 5

        surface = ground

        def color(self, x, z):
            return np.broadcast_to([158, 133, 127], np.shape(x) + (3,))

        def nir(self, x, z):
            return np.full_like(x, 90)

    area = box(9, 2, 27, 12)
    feature = Feature("test-plaza", "area", "brick", area, {"highway": "pedestrian", "area": "yes"})
    output = tmp_path / "brick"
    compile_region(grid, Survey(), [], Scenery([feature], STRtree([area]), grid.polygon),
                   {}, output, DEFAULT_POLICY, registered_facades=False)
    sources = json.loads((output / "sources.json").read_text())
    assert sources["brick_finish"]["rgb"] == [158, 133, 127]
    manifest = json.loads((output / "manifest.json").read_text())
    scene = trimesh.load_scene(output / "campus.glb", process=False)
    nodes = [n for n in scene.graph.nodes_geometry if "_brick_" in n]
    assert len(nodes) == 2
    for name in nodes:
        transform, key = scene.graph[name]
        mesh = scene.geometry[key]
        offset = transform[:3, 3] + manifest["assembled_origin_east_up_south_m"]
        top = np.unique(mesh.faces[mesh.face_normals[:, 1] > .99])
        world = mesh.vertices[top] + offset
        np.testing.assert_allclose(mesh.visual.uv[top] * REPEAT_M,
                                   world[:, [0, 2]] * [1, -1], atol=1e-5)
        assert mesh.visual.material.normalTexture is not None
        assert np.std(np.asarray(mesh.visual.material.baseColorTexture)[:, :, 0]) > 4
    assert verify(output)["tiles"] == 2
