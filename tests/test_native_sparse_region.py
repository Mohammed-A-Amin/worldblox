import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from shapely import LineString, box
import trimesh


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("fiona")
    path = Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("build_pilot")


def test_unmeasured_walkway_samples_keep_their_denominator(pilot):
    context = SimpleNamespace(bounds=box(0, 0, 20, 20), features=[])
    empty_scene = trimesh.Scene()
    assert pilot.road_clearance(empty_scene, context) == {
        "total": 0, "paired": 0, "buried": 0, "routes": [],
    }
    context.features.append(SimpleNamespace(
        id="footway", kind="road", tags={"highway": "footway"},
        centerline=LineString([(2, 10), (18, 10)]),
    ))
    results = pilot.road_clearance(empty_scene, context)
    assert results["total"] == results["routes"][0]["samples"] == 8
    assert results["paired"] == results["buried"] == 0


def test_no_frontage_preview_uses_a_camera_without_an_airborne_spawn(pilot, tmp_path):
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(), node_name="r00_c00_ground")
    view = {"id": "Overview", "eye": [8, 12, 15], "target": [0, 0, 0]}
    place = pilot.package(scene, "Sparse", tmp_path, {}, [], [view], "source", overview_only=True)
    root = ET.parse(place)
    assert root.find('.//Item[@class="SpawnLocation"]') is None
    camera = root.findtext('.//Item[@class="LocalScript"]/Properties/ProtectedString')
    assert "Enum.CameraType.Scriptable" in camera
    items = {node.findtext("Properties/string[@name='Name']"): node for node in root.iter("Item")}
    recipe = json.loads(items["LocalFacadePlacements"].findtext("Properties/string[@name='Value']"))
    assert recipe["views"] == [view]
    after = items["AfterBuild"].findtext("Properties/ProtectedString")
    assert 'root:SetAttribute("Eye",Vector3.new(table.unpack(v.eye)))' in after
    assert 'root:SetAttribute("Target",Vector3.new(table.unpack(v.target)))' in after


def test_generated_normal_uses_largest_incident_face_when_strip_normals_cancel(pilot):
    mesh = trimesh.Trimesh(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 2, 0), (2, 0, 0)],
        faces=[(0, 1, 2), (0, 3, 4)], process=False,
    )
    original = mesh.vertex_normals.copy()
    with pytest.raises(ValueError, match="Invalid authored vertex normals"):
        pilot.preview.normalize(original)
    kept, fixed = pilot.generated_mesh_shading(mesh)
    assert kept is mesh
    np.testing.assert_allclose(fixed[0], mesh.face_normals[1])
    np.testing.assert_array_equal(fixed[1:], original[1:])
    np.testing.assert_array_equal(mesh.vertex_normals, original)


def test_collapsed_strip_removes_only_zero_area_faces_and_keeps_uvs(pilot):
    vertices = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0)], dtype="f4")
    uv = np.array([(0, 0), (1, 0), (1, 1), (.5, .2)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=[(0, 1, 2), (0, 1, 3)],
                           visual=trimesh.visual.texture.TextureVisuals(uv=uv), process=False)
    kept, normals = pilot.generated_mesh_shading(mesh)
    assert list(mesh.area_faces) == [0.5, 0.0]
    np.testing.assert_array_equal(kept.triangles, mesh.triangles[:1])
    np.testing.assert_array_equal(kept.visual.uv, uv[:3])
    np.testing.assert_array_equal(normals, mesh.vertex_normals[:3])
    assert len(kept.vertices) == 3
