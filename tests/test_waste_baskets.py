import numpy as np
from shapely.geometry import box

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import build_scenery, load_map


class LevelGround:
    def ground(self, x, z):
        return np.zeros_like(x, dtype=float)


def test_outdoor_basket_has_an_open_top_and_rests_on_the_path(monkeypatch, tmp_path):
    grid = Grid()
    nodes = []
    for i, (x, tags) in enumerate([
        (1, {}), (9, {}),
        (5, {"amenity": "waste_basket", "width": "0.6", "height": "1.1", "material": "wood"}),
        (6, {"amenity": "waste_basket", "indoor": "yes"}),
        (7, {"amenity": "waste_basket", "waste": "cigarettes"}),
        (8, {"amenity": "waste_basket", "support": "wall"}),
    ], 1):
        lon, lat = grid.lonlat(x, 5)
        nodes.append(dict(type="node", id=i, lon=lon, lat=lat, tags=tags))
    path = dict(type="way", id=10, nodes=[1, 2], tags={"highway": "footway", "surface": "concrete"})
    monkeypatch.setattr("worldblox.mapdata._map_boxes", lambda *_: iter(nodes + [path]))
    _, scene, report = load_map(grid, tmp_path)
    assert report["scenery_counts"]["waste_basket"] == 1
    meshes = dict(build_scenery(scene, box(0, 0, 10, 10), LevelGround()))
    probes = np.array([[5, 5], [5.28, 5]])
    wood = meshes["wood"]
    np.testing.assert_allclose(wood.bounds[0, 1], mesh_heights(meshes["concrete"], probes)[0])
    np.testing.assert_allclose(mesh_heights(wood, probes) - wood.bounds[0, 1], [0.035, 1.1])
    assert all(piece.is_volume for piece in wood.split(only_watertight=False))
    for half in (box(0, 0, 5, 10), box(5, 0, 10, 10)):
        half_mesh = dict(build_scenery(scene, half, LevelGround()))["wood"]
        assert half_mesh.is_watertight
        np.testing.assert_allclose(half_mesh.bounds[:, 1], wood.bounds[:, 1])
