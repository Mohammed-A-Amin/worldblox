import numpy as np
from shapely import box
import trimesh

from worldblox.architectural_facade import WallFrame, relief, storefront
from worldblox.architectural_materials import metric_uv


def test_relief_has_an_open_mouth_and_a_recessed_back():
    frame=WallFrame.from_edge((0,0),(8,0))
    outline=box(0,0,8,4)
    mouth=box(2,1,4,3)
    relief_meshes=relief(frame,outline,[dict(mouth=mouth,kind="window")],
                         face_depth=.32,back_depth=.07,wall_role="stone")

    ray=trimesh.util.concatenate(list(relief_meshes.values()))
    hit,_,_=ray.ray.intersects_location([[2.6,2,-4],[1,2,-4]],
                                        [[0,0,1],[0,0,1]],multiple_hits=False)
    assert np.allclose(sorted(hit[:,2]),[-.32,-.07])


def test_shop_uses_local_threshold_and_abstains_on_steep_grade():
    frame=WallFrame.from_edge((0,0),(12.6,0))
    backing=box(0,-1,12.6,5)

    def sidewalk(stations):
        return np.interp(stations,[0,6.3,12.6],[0,.1,1.2])

    shops=storefront(frame,backing,sidewalk)
    assert len(shops)==1
    bay=shops[0]
    door=next(p for p in bay["openings"] if p["kind"]=="door")
    left,_,right,_=door["mouth"].bounds
    assert np.isclose(door["mouth"].bounds[1]-.05,sidewalk([(left+right)*.5])[0])


def test_streetscape_shop_canopy_preserves_openings_and_stays_above_entry():
    frame = WallFrame.from_edge((0, 0), (38, 0))
    backing = box(0, -1, 38, 5)
    old = storefront(frame, backing, 0., seed=2)
    new = storefront(frame, backing, 0., seed=2, streetscape=True)
    assert len(old) == len(new)
    projected = []
    for base, candidate in zip(old, new, strict=True):
        assert base["openings"] == candidate["openings"]
        if "metal" in candidate["modules"]:
            coordinates = frame.project(candidate["modules"]["metal"].vertices)
            projected.extend(coordinates[coordinates[:,2] > .54])
    assert projected and np.min(np.asarray(projected)[:,1]) >= 2.72


def test_material_coordinates_do_not_move_world_triangles():
    mesh=trimesh.creation.box(extents=(1,2,3))
    result=metric_uv(mesh,"brick")
    np.testing.assert_array_equal(mesh.triangles,result.triangles)
    assert result.visual.material.normalTexture.size==(192,192)
    assert np.ptp(result.visual.uv,axis=0).min()>0
