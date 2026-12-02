import json
import struct
from io import BytesIO

import numpy as np
import pytest
import trimesh

from worldblox.cityjson_buildings import convert


def fixture(kind="RoofSurface"):
    # A 10 x 8 rectangle with a 4 x 3 courtyard. Wall variant rotates the same rings upright.
    shape = [[0, 0], [10, 0], [10, 8], [0, 8], [2, 2], [2, 5], [6, 5], [6, 2]]
    xyz = [[x, y, 2] if kind == "RoofSurface" else [x, 0, y] for x, y in shape]
    geo = {
        "lod": "2.2",
        "type": "Solid",
        "boundaries": [[[[0, 1, 2, 3], [4, 5, 6, 7]]]],
        "semantics": {"values": [[0]], "surfaces": [{"type": kind}]},
    }
    return {
        "type": "CityJSON",
        "version": "2.0",
        "metadata": {"referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/7415"},
        "transform": {
            "scale": [0.1, 0.1, 0.1],
            "translate": [90000.25, 430000.7, -2.125],
        },
        "vertices": (np.array(xyz) * 10).tolist(),
        "CityObjects": {"sample": {"type": "Building", "geometry": [geo]}},
    }


def render(source):
    return convert(
        source,
        credit="fixture",
        credit_url="urn:fixture",
        license_url="urn:test",
        source_url="urn:source",
    )


@pytest.mark.parametrize("kind", ["RoofSurface", "WallSurface"])
def test_rotated_polygon_hole_scale_winding_and_embedded_credit(kind):
    raw, receipt = render(fixture(kind))
    scene = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
    node = f"sample_{kind}"
    assert set(scene.graph.nodes_geometry) == {node}
    mesh = scene.geometry[scene.graph[node][1]]
    assert mesh.area == pytest.approx(80 - 12)
    normal = [0, 1, 0] if kind == "RoofSurface" else [0, 0, 1]
    np.testing.assert_allclose(
        mesh.face_normals, np.broadcast_to(normal, mesh.face_normals.shape), atol=1e-5
    )
    assert mesh.visual.material.name == kind
    native = (
        mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
        + receipt["origin_native_east_north_up_m"]
    )
    x, y, h = native.T
    assert x.max() - x.min() == pytest.approx(10)
    assert y.min() == pytest.approx(430000.7)
    assert h.min() == pytest.approx(-0.125 if kind == "RoofSurface" else -2.125)
    assert receipt["surface_counts"] == {kind: 1}
    tree_length = struct.unpack_from("<I", raw, 12)[0]
    tree = json.loads(raw[20 : 20 + tree_length])
    assert tree["asset"]["extras"]["changes"] == receipt["changes"]
    assert tree["asset"]["extras"]["license_url"] == "urn:test"


def test_feature_collection_uses_header_transform_with_independent_indices():
    doc = fixture()
    feature = {
        "type": "CityJSONFeature",
        "CityObjects": doc.pop("CityObjects"),
        "vertices": doc.pop("vertices"),
    }
    doc.update(vertices=[], CityObjects={})
    other = {
        "type": "CityJSONFeature",
        "CityObjects": {"second": feature["CityObjects"]["sample"]},
        "vertices": (np.array(feature["vertices"]) + [30, 110, 8]).tolist(),
    }
    _, receipt = render({"metadata": doc, "features": [feature, other]})
    assert receipt["source_building_count"] == 2
    assert len(receipt["nodes"]) == 2
    extent = np.ptp(receipt["native_bounds_m"], axis=0)
    np.testing.assert_allclose(extent, [13, 19, 0.8])
    with pytest.raises(ValueError, match="Duplicate"):
        render({"metadata": doc, "features": [feature, feature]})


def test_rejects_unsupported_geographic_crs_and_unlabelled_geometry():
    doc = fixture()
    doc["metadata"]["referenceSystem"] = "EPSG:4979"
    with pytest.raises(ValueError, match="metric"):
        render(doc)
    doc = fixture()
    doc["CityObjects"]["sample"]["geometry"][0]["semantics"]["values"] = [[None]]
    with pytest.raises(ValueError, match="semantic"):
        render(doc)


def test_fails_an_unsupported_or_missing_lod_without_inventing_geometry():
    doc = fixture()
    geometry = doc["CityObjects"]["sample"]["geometry"][0]
    geometry["type"] = "MultiSolid"
    with pytest.raises(ValueError, match="Unsupported"):
        render(doc)
    geometry["lod"] = "1.2"
    with pytest.raises(ValueError, match="no supported"):
        render(doc)


def test_collapsed_triangle_is_reported_while_valid_surfaces_are_preserved():
    doc = fixture()
    expected, _ = render(doc)
    geometry = doc["CityObjects"]["sample"]["geometry"][0]
    geometry["boundaries"][0].append([[0, 0, 1]])
    geometry["semantics"]["values"][0].append(0)
    actual, receipt = render(doc)
    assert actual == expected
    assert receipt["collapsed_source_faces"] == {"sample": {"RoofSurface": 1}}
    assert receipt["surface_counts"] == {"RoofSurface": 1}
    geometry["boundaries"][0][-1] = [[0, 1, 1, 2]]
    raw, _ = render(doc)
    scene = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
    assert (scene.geometry["sample_RoofSurface"].area_faces > 0).all()
    # A crossing ring has real vertices even if its signed area cancels.
    geometry["boundaries"][0][-1] = [[0, 2, 1, 3]]
    with pytest.raises(ValueError, match="Zero-area"):
        render(doc)
