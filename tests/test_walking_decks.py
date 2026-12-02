from types import SimpleNamespace

import numpy as np
import trimesh
from shapely.geometry import LineString, box

from worldblox.walking_decks import deck_paths, fit_deck


def fixture():
    footprint = box(0, 0, 12, 12)
    x, y = np.meshgrid(np.arange(.5,12), np.arange(.5,12))
    xy = np.column_stack((x.ravel(),y.ravel()))
    sample = np.full(len(xy), 5.)
    survey = SimpleNamespace(surface_observations=lambda bounds: (xy, sample))
    corners = np.array(footprint.exterior.coords)[:-1]
    top = np.column_stack((corners[:,0], np.full(4,9.), corners[:,1]))
    mesh = trimesh.Trimesh(vertices=np.vstack((top,top-[0,9,0])), faces=[[0,1,2],[0,2,3],[4,6,5],[4,7,6]], process=False)
    path = SimpleNamespace(id="walk", centerline=LineString([(0,4),(12,4)]),
                           tags={"highway":"footway", "indoor":"no", "level":"2"})
    return footprint, xy, sample, survey, mesh, path


def test_deck_fit_and_abstentions():
    p, xy, sample, survey, mesh, path = fixture()
    paths = deck_paths([("part",p,{})],SimpleNamespace(features=[path]))["part"]
    result, info = fit_deck(mesh, p, paths, survey)
    assert info["status"] == "fitted"
    np.testing.assert_allclose(result.vertices[:4,1], 5.)
    np.testing.assert_array_equal(result.vertices[4:], mesh.vertices[4:])
    sample[xy[:,1]>8] = 9.
    old, info = fit_deck(mesh,p,paths,survey)
    assert old is mesh and info["status"] == "coherent upper surface"
    assert fit_deck(mesh,p,paths,object())[0] is mesh
    path.tags["bridge"] = "yes"
    assert not deck_paths([("part",p,{})],SimpleNamespace(features=[path]))
