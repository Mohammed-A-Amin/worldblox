"""Recover every serialized component from GLB face ranges and independently reapply each IFC placement."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import ifcopenshell
import numpy as np
import trimesh
from ifcopenshell import geom
from ifcopenshell.util import element, shape
from scipy.spatial import cKDTree

from worldblox.export import MAX_TRIANGLES, write_json


def symmetric_distance(a, b):
    return max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())


def verify(source, directory, boundary_reference=None):
    data = json.loads((directory / "exterior.json").read_text())
    with source.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest() == data["source_sha256"]
        )
    glb = directory / "exterior.glb"
    assert hashlib.sha256(glb.read_bytes()).hexdigest() == data["sha256"]
    scene = trimesh.load(glb, force="scene", process=False)
    model = ifcopenshell.open(str(source))
    boundary_model = (
        ifcopenshell.open(str(boundary_reference)) if boundary_reference else model
    )
    if boundary_reference:
        with boundary_reference.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == data["boundary_reference"]["sha256"]
            )
    corroborated = {
        guid for guid, row in data["opening_evidence"].items() if row["promoted"]
    }
    used = {k: np.zeros(len(m.faces), dtype=np.int8) for k, m in scene.geometry.items()}
    assert max(len(x) for x in used.values()) <= MAX_TRIANGLES
    model_space = {}
    for name in scene.graph.nodes_geometry:
        transform, key = scene.graph[name]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        model_space[name] = (mesh.triangles[:, :, [0, 2, 1]] * [1, -1, 1]) + data[
            "origin_project_xyz_m"
        ]
    settings = geom.settings()
    settings.set("context-identifiers", ["Body"])
    settings.set("use-world-coords", False)
    selected = [model.by_guid(guid) for guid in data["components"]]
    comparison = geom.iterator(settings, model, 1, include=selected)
    assert comparison.initialize()
    distances, centers, dims, triangles, components = [], [], [], 0, set()
    while True:
        obj = comparison.get()
        guid = obj.guid
        assert guid not in components
        components.add(guid)
        record = data["components"][guid]
        item = model.by_guid(record["assembly_parent"] or guid)
        if guid in corroborated:
            labels = {
                r.InternalOrExternalBoundary
                for r in boundary_model.by_guid(guid).ProvidesBoundaries
            }
            assert labels == {"EXTERNAL"}
            assert any(
                rel.PhysicalOrVirtualBoundary == "PHYSICAL"
                for rel in boundary_model.by_guid(guid).ProvidesBoundaries
            )
            wall = (
                model.by_guid(guid)
                .FillsVoids[0]
                .RelatingOpeningElement.VoidsElements[0]
                .RelatingBuildingElement
            )
            assert (
                wall.is_a("IfcWall")
                and element.get_pset(wall, "Pset_WallCommon", "IsExternal") is True
            )
        else:
            assert (
                element.get_pset(
                    item, "Pset_" + record["class"] + "Common", "IsExternal"
                )
                is True
            )
        geo = obj.geometry
        native = trimesh.transform_points(
            shape.get_vertices(geo), shape.get_shape_matrix(obj)
        )
        source_faces = native[shape.get_faces(geo)]
        emitted = []
        for name, start, count in record["ranges"]:
            assert start >= 0 and count > 0 and start + count <= len(model_space[name])
            used[scene.graph[name][1]][start : start + count] += 1
            emitted.append(model_space[name][start : start + count])
        emitted = np.concatenate(emitted)
        assert len(source_faces) == len(emitted)
        triangles += len(emitted)
        reference = source_faces.reshape(-1, 3)
        found = emitted.reshape(-1, 3)
        distances.append(symmetric_distance(reference, found))
        centers.append(
            symmetric_distance(source_faces.mean(axis=1), emitted.mean(axis=1))
        )
        dims.append(abs(np.ptp(reference, axis=0) - np.ptp(found, axis=0)).max())
        if not comparison.next():
            break
    assert components == set(data["components"]) and all(
        (v == 1).all() for v in used.values()
    )
    assert max(max(distances), max(centers), max(dims)) < 0.0001

    # Full-void walls return zero triangles only when IFC opening subtractions are enabled.
    without_voids = geom.settings()
    without_voids.set("context-identifiers", ["Body"])
    without_voids.set("disable-opening-subtractions", True)
    removed = []
    for guid in data["unmeshed_exterior_ids"]:
        product = model.by_guid(guid)
        if product.HasOpenings:
            normal = geom.create_shape(settings, product)
            uncut = geom.create_shape(without_voids, product)
            if not len(normal.geometry.faces) and len(uncut.geometry.faces):
                removed.append(guid)
    windows_and_doors = {}
    for kind in ("Window", "Door"):
        all_products = model.by_type("Ifc" + kind)
        external = {
            p.GlobalId
            for p in all_products
            if element.get_pset(p, f"Pset_{kind}Common", "IsExternal") is True
        }
        exported = {k for k, v in data["components"].items() if v["class"] == kind}
        added = {k for k in corroborated if data["components"][k]["class"] == kind}
        assert external | added == exported
        windows_and_doors[kind] = {
            "explicit_exterior": len(external),
            "corroborated_despite_flag": len(added),
            "exported": len(exported),
            "total": len(all_products),
            "distinct_explicit_filled_openings": len(
                {x for k in exported for x in data["components"][k]["fills_openings"]}
            ),
        }
    return {
        "source_sha256": data["source_sha256"],
        "glb_sha256": data["sha256"],
        "schema": data["schema"],
        "ifcopenshell_version": data["ifcopenshell"],
        "source_length_unit_m": data["source_length_unit_m"],
        "bytes": glb.stat().st_size,
        "triangles": triangles,
        "peak_triangles_per_mesh": max(map(len, used.values())),
        "nodes": len(used),
        "unassigned_material_nodes": sum("_unassigned_" in n for n in used),
        "components": len(components),
        "explicit_exterior_components": sum(
            not x["assembly_parent"] and guid not in corroborated
            for guid, x in data["components"].items()
        ),
        "boundary_disagrees_with_explicit_exterior": sum(
            x["source_is_external"] is True
            and x["boundary_same_placement"]
            and x["boundary_labels"] == ["INTERNAL"]
            for x in data["opening_evidence"].values()
        ),
        "geometry_types": dict(
            Counter(v["ifc_type"] for v in data["components"].values())
        ),
        "external_assemblies_exported_through_parts": len(
            set(data["assembly_children"].values())
        ),
        "assembly_children": len(data["assembly_children"]),
        "unmeshed_exterior_bodies": len(data["unmeshed_exterior_ids"]),
        "bodies_fully_cut_by_openings": len(removed),
        "windows_and_doors": windows_and_doors,
        "extent_glb_xyz_m": scene.extents.tolist(),
        "max_symmetric_vertex_distance_m": max(distances),
        "max_symmetric_face_center_distance_m": max(centers),
        "max_component_extent_error_m": max(dims),
        "source_url": data["source_url"],
        "credit": data["credit"],
        "license_url": data["license_url"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--boundary-reference", type=Path)
    args = parser.parse_args()
    write_json(
        args.directory / "roundtrip.json",
        verify(args.source, args.directory, args.boundary_reference),
    )
