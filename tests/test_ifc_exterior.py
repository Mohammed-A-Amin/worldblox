from io import BytesIO

import numpy as np
import pytest
import trimesh

from worldblox.ifc_exterior import convert

ifcopenshell = pytest.importorskip("ifcopenshell")
from ifcopenshell.api import aggregate, context, geometry, project, pset, root, unit


def fixture(path, *, include_exterior=True):
    model = project.create_file(version="IFC4")
    root.create_entity(model, ifc_class="IfcProject", name="Test project")
    unit.assign_unit(model)
    ctx = context.add_context(model, context_type="Model")
    body = context.add_context(
        model,
        context_type="Model",
        context_identifier="Body",
        parent=ctx,
        target_view="MODEL_VIEW",
    )

    def product(kind, flag, *, with_body=True):
        obj = root.create_entity(model, ifc_class="Ifc" + kind)
        if flag is not None:
            props = pset.add_pset(model, product=obj, name="Pset_" + kind + "Common")
            pset.edit_pset(model, pset=props, properties={"IsExternal": flag})
        if with_body:
            rep = geometry.add_wall_representation(
                model, context=body, length=2, height=2.5, thickness=0.14
            )
            geometry.assign_representation(model, product=obj, representation=rep)
            matrix = np.array(
                [
                    [0, -1, 0, 700012.125],
                    [1, 0, 0, 4740003.625],
                    [0, 0, 1, 25.375],
                    [0, 0, 0, 1],
                ]
            )
            geometry.edit_object_placement(model, product=obj, matrix=matrix)
        return obj

    yes = product("Window", include_exterior)
    product("Window", False)
    product("Door", None)
    shell = product("Wall", include_exterior, with_body=False)
    child = product("BuildingElementPart", None)
    excluded = product("BuildingElementPart", False)
    aggregate.assign_object(model, products=[child, excluded], relating_object=shell)
    model.write(str(path))
    return yes.GlobalId, shell.GlobalId, child.GlobalId


def run(path):
    return convert(
        path,
        credit="Fixture",
        source_url="urn:fixture",
        license_url="urn:fixture-license",
    )


def test_direct_and_decomposed_exteriors_filter_rotate_and_scale(tmp_path):
    path = tmp_path / "test.ifc"
    window, wall, child = fixture(path)
    raw, report = run(path)
    assert set(report["components"]) == {window, child}
    assert report["assembly_children"] == {child: wall}
    assert report["components"][child]["assembly_parent"] == wall
    assert report["unmeshed_exterior_ids"] == []
    assert report["counts"]["Window"] == {"interior": 1, "exterior": 1}
    assert report["counts"]["Door"] == {"unknown": 1}
    scene = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
    for item in report["components"].values():
        [[node, start, count]] = item["ranges"]
        assert (start, count) == (0, 12)
        mesh = scene.geometry[scene.graph[node][1]]
        normals = mesh.vertex_normals[mesh.faces]
        np.testing.assert_allclose(
            normals,
            np.broadcast_to(mesh.face_normals[:, None, :], normals.shape),
            atol=1e-6,
        )
        native = (
            mesh.vertices[:, [0, 2, 1]] * [1, -1, 1] + report["origin_project_xyz_m"]
        )
        np.testing.assert_allclose(
            native.min(axis=0), [700011.985, 4740003.625, 25.375], atol=5e-6, rtol=0
        )
        np.testing.assert_allclose(
            native.max(axis=0), [700012.125, 4740005.625, 27.875], atol=5e-6, rtol=0
        )


def test_no_explicitly_external_products(tmp_path):
    path = tmp_path / "test.ifc"
    fixture(path, include_exterior=False)
    with pytest.raises(ValueError, match="explicitly marked exterior"):
        run(path)


@pytest.mark.parametrize(
    ("boundary_label", "boundary_type", "shift_m", "expected"),
    [
        ("EXTERNAL", "PHYSICAL", 0, True),
        ("INTERNAL", "PHYSICAL", 0, False),
        ("EXTERNAL", "PHYSICAL", 0.1, False),
        ("EXTERNAL", "VIRTUAL", 0, False),
    ],
)
def test_opening_requires_exterior_host_and_matching_external_boundary(
    tmp_path, boundary_label, boundary_type, shift_m, expected
):
    source, reference = tmp_path / "source.ifc", tmp_path / "reference.ifc"
    fixture(source)
    model = ifcopenshell.open(str(source))
    window = model.by_type("IfcWindow")[1]
    wall = model.by_type("IfcWall")[0]
    hole = root.create_entity(model, ifc_class="IfcOpeningElement")
    model.create_entity(
        "IfcRelVoidsElement",
        GlobalId=ifcopenshell.guid.new(),
        RelatingBuildingElement=wall,
        RelatedOpeningElement=hole,
    )
    model.create_entity(
        "IfcRelFillsElement",
        GlobalId=ifcopenshell.guid.new(),
        RelatingOpeningElement=hole,
        RelatedBuildingElement=window,
    )
    model.write(str(source))
    space = root.create_entity(model, ifc_class="IfcSpace")
    model.create_entity(
        "IfcRelSpaceBoundary",
        GlobalId=ifcopenshell.guid.new(),
        RelatingSpace=space,
        RelatedBuildingElement=window,
        PhysicalOrVirtualBoundary=boundary_type,
        InternalOrExternalBoundary=boundary_label,
    )
    if shift_m:
        coords = window.ObjectPlacement.RelativePlacement.Location.Coordinates
        window.ObjectPlacement.RelativePlacement.Location.Coordinates = (
            coords[0] + shift_m * 1000,
            *coords[1:],
        )
    model.write(str(reference))
    _, report = convert(
        source,
        credit="Fixture",
        source_url="urn:fixture",
        license_url="urn:license",
        boundary_reference=reference,
        boundary_url="urn:boundary",
    )
    assert (window.GlobalId in report["components"]) is expected
    assert report["opening_evidence"][window.GlobalId]["promoted"] is expected
