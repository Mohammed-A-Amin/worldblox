"""Geometry regressions for semantic specialty structures."""

from pathlib import Path
import runpy

import numpy as np
from shapely import box
import trimesh

from worldblox.experiment import mesh_heights


PROCEDURES = runpy.run_path(str(Path(__file__).resolve().parents[1]
                               / "research/berkeley/accuracy-pilot/specialty_buildings.py"))


def test_mapped_bell_tower_keeps_a_low_plinth_and_uses_mapped_peak():
    core = box(2, 2, 8.7, 8.7)
    outside = box(.5, .5, 10.2, 10.2)
    plinth = outside.difference(core)
    tags = dict(building="bell_tower", height="93.6", amenity="clock",
                display="analog", **{"roof:shape":"pyramidal"})
    features = [("w1", core, tags), ("w2", plinth, {"building":"bell_tower"})]
    scene = trimesh.Scene()
    solid = PROCEDURES["_solid"]
    for ident, polygon in (("w1",core),("w2",plinth)):
        node = f"r00_c00_{ident}_0_0_0_building"
        scene.add_geometry(solid(polygon,0.,77.),node_name=node,geom_name=node)

    refined = PROCEDURES["refine_specialty_buildings"](scene, features, np.zeros(3))

    assert refined["excluded_features"] == ["w1","w2"]
    assert refined["edits"][0]["clock_faces"] == 4
    assert abs(refined["edits"][0]["modeled_peak_m"]-93.95)<.001
    assert "r00_c00_w2_0_0_0_building" not in scene.graph.nodes_geometry
    skin = scene.geometry["r00_c00_w1_0_0_0_building"]
    assert mesh_heights(skin,np.array([[1.,1.]]))[0]<3.


def test_tread_uses_exact_intersecting_terrain_heights():
    terrain = np.array([[(0,0,0),(0,2,4),(4,0,0)],[(0,2,4),(4,0,4),(4,0,0)]],float)
    ground = PROCEDURES["_ground_envelope"](terrain)
    assert np.isclose(ground(box(1,1,3,2.7)),1.35)
    assert np.isclose(ground(box(2,1,4,4)),1.)
    assert ground(box(8,8,9,9)) == -np.inf


def test_stage_deck_clears_ground_without_rebuilding_a_roof():
    poly = box(0,0,16,8)
    host = PROCEDURES["_solid"](poly,12.,28.)
    selected, record = PROCEDURES["_stage_deck"](poly,host,14.25,14.12,.83,np.array([5.,100.,2.]))
    assert np.isclose(record["stage_elevation_m"],114.275)
    mesh = selected["building"]
    tops = mesh_heights(mesh,np.array([[3.,2.],[5.,5.],[13.,7.]]))
    np.testing.assert_allclose(tops,14.275,atol=1e-7)
