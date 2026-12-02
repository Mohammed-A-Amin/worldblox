"""Export explicitly exterior IFC building components as a local, metre-scale GLB."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import trimesh

from .export import MAX_TRIANGLES, write_json
from .grid import METERS_PER_STUD

# These base entities define a corresponding Pset_<base>Common.IsExternal.
CLASSES = (
    "Door",
    "Window",
    "Wall",
    "Roof",
    "Slab",
    "CurtainWall",
    "Railing",
    "Column",
    "Covering",
    "Member",
    "Plate",
    "Beam",
    "Stair",
    "Ramp",
)


def _rgba(style):
    if style is None:
        return (180, 180, 180, 255)
    color = style.diffuse
    opacity = 1.0 - style.transparency if np.isfinite(style.transparency) else 1.0
    return tuple(
        int(x)
        for x in np.rint(
            255 * np.clip([color.r(), color.g(), color.b(), opacity], 0, 1)
        )
    )


def _assembly_bodies(product):
    from ifcopenshell.util import element

    # An aggregate may carry the exterior flag while only its material layers carry geometry.
    reps = product.Representation.Representations if product.Representation else ()
    if any(r.RepresentationIdentifier == "Body" for r in reps):
        return
    for part in element.get_parts(product):
        if (
            part.is_a("IfcBuildingElementPart")
            and element.get_pset(part, "Pset_BuildingElementPartCommon", "IsExternal")
            is not False
        ):
            yield part


def _opening_evidence(model, boundary_model):
    from ifcopenshell.util import element, placement, unit

    boundary_labels = defaultdict(set)
    physical = set()
    for boundary in boundary_model.by_type("IfcRelSpaceBoundary"):
        part = boundary.RelatedBuildingElement
        if part and (part.is_a("IfcWindow") or part.is_a("IfcDoor")):
            boundary_labels[part.GlobalId].add(boundary.InternalOrExternalBoundary)
            if boundary.PhysicalOrVirtualBoundary == "PHYSICAL":
                physical.add(part.GlobalId)
    units = unit.calculate_unit_scale(model)
    boundary_units = unit.calculate_unit_scale(boundary_model)
    evidence = {}
    for kind in ("Window", "Door"):
        for part in model.by_type("Ifc" + kind):
            hosts = [
                relation.RelatingBuildingElement
                for fill in part.FillsVoids
                for relation in fill.RelatingOpeningElement.VoidsElements
            ]
            if len(hosts) != 1 or not hosts[0].is_a("IfcWall"):
                continue
            host = hosts[0]
            if element.get_pset(host, "Pset_WallCommon", "IsExternal") is not True:
                continue
            labels = boundary_labels[part.GlobalId]
            own = element.get_pset(part, f"Pset_{kind}Common", "IsExternal")
            if own is True and labels in ({"EXTERNAL"}, set()):
                continue
            matched = False
            if labels:
                other = boundary_model.by_guid(part.GlobalId)
                positions = (part.ObjectPlacement, other.ObjectPlacement)
                if part.is_a() == other.is_a() and all(
                    pos and pos.is_a("IfcLocalPlacement") for pos in positions
                ):
                    a, b = (placement.get_local_placement(pos) for pos in positions)
                    matched = bool(
                        np.allclose(a[:3, :3], b[:3, :3], atol=1e-6, rtol=0)
                        and np.allclose(
                            a[:3, 3] * units,
                            b[:3, 3] * boundary_units,
                            atol=0.001,
                            rtol=0,
                        )
                    )
            evidence[part.GlobalId] = {
                "kind": kind,
                "source_is_external": own,
                "exterior_wall": host.GlobalId,
                "boundary_labels": sorted(labels),
                "boundary_same_placement": matched,
                "has_physical_boundary": part.GlobalId in physical,
                "promoted": own is not True
                and labels == {"EXTERNAL"}
                and part.GlobalId in physical
                and matched,
            }
    return evidence


def _select_exteriors(model, evidence):
    from ifcopenshell.util import element

    counts, selected = defaultdict(Counter), {}
    assembly_parts = {}
    for kind in CLASSES:
        pset = f"Pset_{kind}Common"
        for product in model.by_type(f"Ifc{kind}"):
            flag = element.get_pset(product, pset, "IsExternal")
            state = (
                "exterior"
                if flag is True
                else "interior"
                if flag is False
                else "unknown"
            )
            counts[kind][state] += 1
            if flag is not True and not evidence.get(product.GlobalId, {}).get(
                "promoted"
            ):
                continue
            selected[product.id()] = (kind, product)
            for part in _assembly_bodies(product):
                selected[part.id()] = (kind, part)
                assembly_parts[part.GlobalId] = product.GlobalId
    if not selected:
        raise ValueError("No supported components explicitly marked exterior")

    return counts, selected, assembly_parts


def _tessellate(model, selected, assembly_parts):
    from ifcopenshell import geom
    from ifcopenshell.util import shape

    # Only 3D bodies with the source's wall-void subtractions applied belong in the scene.
    settings = geom.settings()
    settings.set("context-identifiers", ["Body"])
    settings.set("use-world-coords", True)
    settings.set(
        "weld-vertices", False
    )  # Preserve surface normals on each side of a hard edge.
    settings.set("apply-default-materials", False)
    iterator = geom.iterator(
        settings, model, 1, include=[p for _, p in selected.values()]
    )
    if not iterator.initialize():
        raise ValueError("No exterior body geometry could be tessellated")

    batches, parts = defaultdict(list), {}
    seen = set()
    origin = None
    while True:
        item = iterator.get()
        kind, product = selected[item.id]
        if item.guid in parts:
            raise ValueError(f"Duplicate GlobalId {item.guid}")
        geo = item.geometry
        faces = shape.get_faces(geo)
        if len(faces):
            vertices = shape.get_vertices(geo)
            if not np.isfinite(vertices).all():
                raise ValueError(f"Nonfinite vertices in {item.guid}")
            if origin is None:
                origin = np.floor(vertices[0])
            local = (vertices - origin)[:, [0, 2, 1]] * [1, 1, -1]
            normals = shape.get_normals(geo)[:, [0, 2, 1]] * [1, 1, -1]
            if normals.shape != local.shape or not np.isfinite(normals).all():
                raise ValueError(f"Missing or nonfinite surface normals in {item.guid}")
            slots = shape.get_faces_material_style_ids(geo)
            styles = geo.materials
            record = {
                "class": kind,
                "ifc_type": product.is_a(),
                "assembly_parent": assembly_parts.get(item.guid),
                "name": product.Name,
                "ranges": [],
                "fills_openings": sorted(
                    rel.RelatingOpeningElement.GlobalId
                    for rel in getattr(product, "FillsVoids", ())
                ),
            }
            parts[item.guid] = record
            seen.add(item.id)
            for slot in np.unique(slots):
                style = styles[slot] if slot >= 0 else None
                # Merge identical visible finishes across IFC style entities, retaining each source component's face ranges.
                key = kind, _rgba(style), style is None
                chosen = faces[slots == slot]
                batches[key].append((item.guid, local, normals, chosen))
        if not iterator.next():
            break
    if not parts:
        raise ValueError("The selected exterior bodies contain no triangles")

    return batches, parts, origin, seen


def _batch_scene(batches, parts):
    scene = trimesh.Scene()
    for (kind, rgba, fallback), items in sorted(batches.items()):
        label = f"{kind}_{bytes(rgba).hex()}{'_unassigned' if fallback else ''}"
        material = trimesh.visual.material.PBRMaterial(
            name=label,
            baseColorFactor=rgba,
            metallicFactor=0,
            roughnessFactor=0.8,
            alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE",
        )
        group, size, index = [], 0, 0
        for guid, xyz, normals, faces in sorted(items, key=lambda row: row[0]):
            start = 0
            while start < len(faces):
                count = min(len(faces) - start, MAX_TRIANGLES - size)
                node = f"{label}_{index}"
                span = faces[start : start + count]
                referenced, inverse = np.unique(span, return_inverse=True)
                group.append(
                    trimesh.Trimesh(
                        vertices=xyz[referenced],
                        vertex_normals=normals[referenced],
                        faces=inverse.reshape(-1, 3),
                        process=False,
                    )
                )
                parts[guid]["ranges"].append([node, size, count])
                size += count
                start += count
                if size == MAX_TRIANGLES:
                    _add(scene, node, group, material)
                    group, size, index = [], 0, index + 1
        if size:
            _add(scene, f"{label}_{index}", group, material)

    return scene


def convert(
    source,
    *,
    credit,
    source_url,
    license_url,
    boundary_reference=None,
    boundary_url=None,
):
    import ifcopenshell
    from ifcopenshell.util import unit

    model = ifcopenshell.open(str(source))
    if (boundary_reference is None) != (boundary_url is None):
        raise ValueError("Supply both a boundary reference and its source URL")
    boundary = (
        ifcopenshell.open(str(boundary_reference)) if boundary_reference else model
    )
    evidence = _opening_evidence(model, boundary)
    counts, selected, assembly_parts = _select_exteriors(model, evidence)
    batches, parts, origin, seen = _tessellate(model, selected, assembly_parts)
    scene = _batch_scene(batches, parts)
    meta = {
        "source_url": source_url,
        "credit": credit,
        "license_url": license_url,
        "changes": "Selected exterior IFC bodies using explicit flags or corroborated hosted openings, tessellated, grouped triangles by visible diffuse color and opacity, and transformed project axes to local glTF metres.",
        "source_frame": "IFC project XYZ. Global geographic registration has not been verified.",
        "origin_project_xyz_m": origin.tolist(),
        "glb_axes": ["project +X", "project +Z", "project -Y"],
    }

    if boundary_reference:
        with Path(boundary_reference).open("rb") as stream:
            meta["boundary_reference"] = {
                "source_url": boundary_url,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }

    def credits(tree):
        tree["asset"]["copyright"] = f"{credit} | {license_url}"
        tree["asset"]["extras"] = meta

    raw = trimesh.exchange.gltf.export_glb(
        scene, include_normals=True, tree_postprocessor=credits
    )
    with Path(source).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    represented_parents = {
        row["assembly_parent"] for row in parts.values() if row["assembly_parent"]
    }
    receipt = {
        **meta,
        "source_sha256": digest,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "ifcopenshell": ifcopenshell.version,
        "schema": model.schema,
        "source_length_unit_m": unit.calculate_unit_scale(model),
        "glb_metres_per_unit": 1,
        "metres_per_stud": METERS_PER_STUD,
        "bounds_local_glb_m": scene.bounds.tolist(),
        "counts": counts,
        "assembly_children": assembly_parts,
        "opening_evidence": evidence,
        "unmeshed_exterior_ids": sorted(
            selected[i][1].GlobalId
            for i in selected.keys() - seen
            if selected[i][1].GlobalId not in represented_parents
        ),
        "components": parts,
    }
    return raw, receipt


def _add(scene, name, group, material):
    mesh = trimesh.util.concatenate(group)
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    scene.add_geometry(mesh, geom_name=name, node_name=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--boundary-reference",
        type=Path,
        help="Optional compatible IFC with space-boundary labels, covered by the supplied credit and license",
    )
    parser.add_argument("--boundary-url")
    for option in ("credit", "source-url", "license-url"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    if bool(args.boundary_reference) != bool(args.boundary_url):
        parser.error(
            "--boundary-reference and --boundary-url must be supplied together"
        )
    input_paths = {args.source.resolve()}
    if args.boundary_reference:
        input_paths.add(args.boundary_reference.resolve())
    if args.output.suffix.lower() != ".glb" or input_paths & {
        args.output.resolve(),
        args.output.with_suffix(".json").resolve(),
    }:
        parser.error("Output must be a .glb with distinct source and receipt paths")
    raw, receipt = convert(
        args.source,
        credit=args.credit,
        source_url=args.source_url,
        license_url=args.license_url,
        boundary_reference=args.boundary_reference,
        boundary_url=args.boundary_url,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    write_json(args.output.with_suffix(".json"), receipt)


if __name__ == "__main__":
    main()
