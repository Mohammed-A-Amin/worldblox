import numpy as np
import pytest
import shapely
from shapely.affinity import rotate, translate
from shapely import box

from worldblox.experiment import mesh_heights
from worldblox.roof_composition import make_roof_shell, partition_planes, roof_profile, split_wings


@pytest.mark.parametrize(("shape", "count"), [("hipped",4),("gabled",2),("pyramidal",4)])
def test_pitched_roof_uses_exact_planes_on_a_rotated_footprint(shape, count):
    polygon = translate(rotate(box(0,0,30,16),18),501.1,307.2)
    roof, basis, eave, slopes, offsets = roof_profile(
        polygon, {"roof:shape":shape,"roof:height":"3"}, "modern_grid", np.empty((0,2)),np.empty(0),15.)
    pieces = partition_planes(polygon,slopes,offsets+eave)
    mesh = make_roof_shell(pieces,1.2)
    assert roof == shape and basis == "mapped roof shape" and len(pieces) == count
    assert mesh.is_volume and mesh.bounds[0,1] == pytest.approx(1.2)
    assert mesh.bounds[1,1] == pytest.approx(15.,abs=1e-4)
    assert shapely.union_all([p for p,_,_ in pieces]).symmetric_difference(polygon).area < 1e-4


def test_flat_terrace_joins_the_base_without_filling_the_courtyard():
    courtyard = box(10,8,15,13)
    footprint = box(0,0,30,24).difference(courtyard)
    upper = box(19,5,26,15)
    lower = footprint.difference(upper)
    direction = np.zeros(2)
    mesh = make_roof_shell([(lower,direction,9.),(upper,direction,12.)],1.)
    assert mesh.is_volume
    heights = mesh_heights(mesh,np.array([[3,2],[22,9],[12,10]]))
    np.testing.assert_allclose(heights,[9,12,np.nan],equal_nan=True)


def test_inferred_gable_respects_mapped_shape_and_holds_original_peak():
    polygon = box(0, 0, 18, 9)
    tags = {"building": "house"}
    empty = np.empty((0, 2))
    shape, basis, eave, slopes, offsets = roof_profile(
        polygon, tags, "wood_residential", empty, np.empty(0), 9., streetscape=True)
    assert shape == "gabled" and basis == "inferred elongated residential footprint"
    mesh = make_roof_shell(partition_planes(polygon, slopes, offsets + eave), 1.)
    assert mesh.is_volume and mesh.bounds[1, 1] == pytest.approx(9.)

    flat = roof_profile(polygon, {**tags, "roof:shape": "flat"}, "wood_residential",
                        empty, np.empty(0), 9., streetscape=True)
    mapped = roof_profile(polygon, tags, "wood_residential", np.array([[4., 4.]]),
                          np.array([9.]), 9., streetscape=True)
    assert flat[:2] == ("flat", "mapped roof shape")
    assert mapped[0] == "hipped"


def test_different_eaves_join_the_perimeter_walls():
    direction = np.zeros(2)
    mesh = make_roof_shell([(box(0,0,10,10),direction,8.),
                            (box(10,0,20,10),direction,12.)],1.)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh_heights(mesh,np.array([[5,5],[15,5]])),[8,12])


def test_nearly_equal_planes_do_not_create_a_vertical_sliver_at_export():
    direction = np.zeros(2)
    mesh = make_roof_shell([(box(0,0,10,10),direction,100.),
                            (box(10,0,20,10),direction,100.000002)],90.)
    mesh.vertices = mesh.vertices.astype(np.float32)
    assert mesh.is_volume and mesh.nondegenerate_faces().all()
    assert len(mesh.faces) == 20


def test_micron_long_roof_edge_stays_closed_at_studio_precision():
    z = 82.142098
    footprint = shapely.Polygon([(0,z),(10,z),(10,z+.000001),(10,95),(0,95)])
    mesh = make_roof_shell([(footprint, np.array([0., .13]), 105.)], 80.)
    mesh.vertices = mesh.vertices.astype(np.float32)
    mesh.merge_vertices()
    assert mesh.is_volume and mesh.nondegenerate_faces().all()
    np.testing.assert_allclose(mesh_heights(mesh, np.array([[5., 85.], [5., 90.]])),
                               [105.+.13*85., 105.+.13*90.], atol=1e-5)


def test_l_shaped_wings_share_a_closed_shell_and_eaves():
    footprint = shapely.union_all([box(0,0,23,12),box(0,12,11,30)])
    wings = split_wings(footprint)
    assert len(wings)==2
    regions = []
    for wing in wings:
        _,_,_,slope,offset = roof_profile(wing,{"roof:shape":"hipped","roof:height":"2.5"},
                                          "classical_masonry",np.empty((0,2)),np.empty(0),12.)
        regions.extend(partition_planes(wing,slope,offset+9.5))
    mesh = make_roof_shell(regions,1.)
    assert mesh.is_volume and mesh.bounds[1,1]==pytest.approx(12.)
    footing = shapely.union_all(shapely.polygons(mesh.triangles[mesh.face_normals[:,1]<-.99][:,:,[0,2]]))
    assert footing.symmetric_difference(footprint).area<1e-4
