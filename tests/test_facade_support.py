from pathlib import Path
import runpy

import numpy as np
from shapely import STRtree, box
import trimesh

from worldblox.architectural_facade import WallFrame
from worldblox.facade_support import covers_module, level_eave, wall_surface


def upright_panel(left, right, bottom, top, z=0):
    a = (left, bottom, z)
    b = (left, top, z)
    c = (right, top, z)
    d = (right, bottom, z)
    return [[a, b, c], [a, c, d]]


def test_uses_local_wall_cap_and_leaves_openings_clear():
    triangles = np.array(
        upright_panel(0, 5, 0, 4)
        + upright_panel(5, 10, 0, 8)
        + upright_panel(10, 12, 3, 8)
        + upright_panel(0, 5, 0, 9, z=0.2)
        + [face[::-1] for face in upright_panel(0, 5, 0, 9, z=0.03)]
        + [[(0, 10, 0), (5, 10, 0), (5, 10, 0.1)]]
    )
    surface = wall_surface(triangles, np.array([0, 0]), np.array([12, 0]))
    bounds = np.array([[-0.5, -0.5, -0.1], [0.5, 0.5, 0.1]])

    assert covers_module(surface, 2, 3, bounds, 1)
    assert covers_module(surface, 7, 6, bounds, 1)
    assert not covers_module(surface, 2, 6, bounds, 1)
    assert not covers_module(surface, 5.25, 6, bounds, 1)
    assert not covers_module(surface, 11, 2, bounds, 1)
    assert level_eave(surface, 1, 4) == 4
    assert level_eave(surface, 6, 9) == 8
    assert level_eave(surface, 4, 6) is None


def test_cornice_uses_lowest_height_of_the_full_bay():
    triangles = np.array([
        [(0, 0, 0), (0, 4, 0), (8, 4.2, 0)],
        [(0, 0, 0), (8, 4.2, 0), (8, 0, 0)],
    ])
    surface = wall_surface(triangles, np.array([0, 0]), np.array([8, 0]))

    assert np.isclose(level_eave(surface, 2, 6), 4.05)
    assert level_eave(surface, 7, 9) is None


def test_recess_cuts_only_the_outward_skin_and_preserves_the_wall_plane():
    path=Path(__file__).resolve().parents[1]/"research/berkeley/accuracy-pilot/facade_detail.py"
    cut_openings=runpy.run_path(str(path))["cut_openings"]
    triangles=np.array(upright_panel(0,4,0,3)+
                       [face[::-1] for face in upright_panel(0,4,0,3,z=.08)])
    mesh=trimesh.Trimesh(vertices=triangles.reshape(-1,3),faces=np.arange(12).reshape(-1,3),process=False)
    frame=WallFrame.from_edge((0,0),(4,0))
    mouths=[box(.5,.5,1.5,2.5),box(2,.5,3.5,2.5)]
    cut,area=cut_openings(mesh,np.eye(4),[(frame,mouths,STRtree(mouths))])

    assert np.isclose(area,5)
    np.testing.assert_allclose(cut.area_faces[cut.face_normals[:,2]<0].sum(),7)
    np.testing.assert_allclose(cut.area_faces[cut.face_normals[:,2]>0].sum(),12)
    hit,_,_=cut.ray.intersects_location([[1,1,-1],[1.75,1,-1]],
                                        [[0,0,1],[0,0,1]],multiple_hits=False)
    np.testing.assert_allclose(sorted(hit[:,2]),[0,.08])


def test_pavement_uv_coordinates_match_across_local_tile_origins():
    path = Path(__file__).resolve().parents[1]/"research/berkeley/accuracy-pilot/pavement_finish.py"
    finish_paving = runpy.run_path(str(path))["finish_paving"]
    scene = trimesh.Scene()
    original = trimesh.creation.box(extents=(3.,.15,2.))
    for tile, x in (("r00_c00",0.),("r00_c01",3.)):
        node = tile+"_concrete_0"
        matrix = trimesh.transformations.translation_matrix((x,0,0))
        scene.add_geometry(original.copy(),node_name=node,geom_name=node,transform=matrix)
    count = finish_paving(scene,np.array([58.,4.,21.]))
    assert count["concrete"] == 2
    a,b = (scene.geometry[name] for name in ("r00_c00_concrete_0","r00_c01_concrete_0"))
    np.testing.assert_array_equal(a.vertices,original.vertices)
    np.testing.assert_array_equal(b.faces,original.faces)
    np.testing.assert_allclose(a.visual.uv[a.vertices[:,0]>0],b.visual.uv[b.vertices[:,0]<0])
    assert a.visual.material is b.visual.material
