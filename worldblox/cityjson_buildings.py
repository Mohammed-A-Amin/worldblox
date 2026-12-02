"""Import semantic LoD2.2 building solids from a metric regional CityJSON 2.0 source."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import mapbox_earcut
import numpy as np
import trimesh
from pyproj import CRS

from .export import MAX_TRIANGLES, write_json
from .grid import METERS_PER_STUD

MATERIAL_COLORS = {
    "RoofSurface": [131, 108, 97, 255],
    "WallSurface": [192, 175, 155, 255],
    "GroundSurface": [115, 114, 109, 255],
}


def _documents(doc):
    if doc.get("type") == "CityJSON":
        return doc, [doc]
    header = doc["metadata"]
    features = doc["features"] if "features" in doc else [doc["feature"]]
    if any(item.get("type") != "CityJSONFeature" for item in features):
        raise ValueError("Expected CityJSONFeature entries in the API response")
    return header, features


def _triangulate_surface(vertices, rings):
    """Preserve concavity, holes and source winding in a wall or roof's dominant plane."""
    indices = np.concatenate(rings)
    if not np.issubdtype(indices.dtype, np.integer) or any(len(r) < 3 for r in rings):
        raise ValueError("Invalid CityJSON polygon rings")
    if indices.min() < 0 or indices.max() >= len(vertices):
        raise ValueError("Invalid CityJSON vertex index")
    points = vertices[indices]
    # Quantized CityJSON sometimes repeats an endpoint in a nominal triangle.
    # Fewer than three distinct positions cannot bound any surface area.
    if len(rings) == 1 and len(np.unique(points, axis=0)) < 3:
        return None
    centered = points - points[0]
    outer = centered[: len(rings[0])]
    normal = np.cross(outer, np.roll(outer, -1, axis=0)).sum(axis=0)
    if np.linalg.norm(normal) < 1e-9:
        raise ValueError("Zero-area CityJSON surface")
    dominant_axis = np.argmax(abs(normal))
    xy = np.delete(centered, dominant_axis, axis=1)
    ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)
    faces = mapbox_earcut.triangulate_float64(xy, ends).reshape(-1, 3).copy()
    ring_areas = []
    for ring in np.split(xy, ends[:-1]):
        ring_areas.append(
            abs(
                ring[:, 0] @ np.roll(ring[:, 1], -1)
                - ring[:, 1] @ np.roll(ring[:, 0], -1)
            )
        )
    expected_twice_area = ring_areas[0] - sum(ring_areas[1:])
    a, b, c = centered[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    twice_area = abs(normals[:, dominant_axis]).sum()
    if expected_twice_area <= 0 or not np.isclose(
        twice_area, expected_twice_area, atol=1e-7, rtol=1e-7
    ):
        raise ValueError("Triangulation did not preserve the source polygon area")
    reverse = (normals @ normal) < 0
    faces[reverse] = faces[reverse, ::-1]
    # Earcut can retain a triangle between repeated vertices of a valid ring.
    # Its area is zero and glTF cannot supply a unit normal for its isolated tip.
    faces = faces[np.any(normals != 0, axis=1)]
    mesh = trimesh.Trimesh(vertices=points, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _surface_meshes(geometry, vertices):
    if geometry["type"] != "Solid":
        raise ValueError(f"Unsupported LoD2.2 geometry {geometry['type']}")
    semantics = geometry["semantics"]
    for shell, labels in zip(geometry["boundaries"], semantics["values"], strict=True):
        for rings, label in zip(shell, labels, strict=True):
            if type(label) is not int or not 0 <= label < len(semantics["surfaces"]):
                raise ValueError("Unlabelled or invalid semantic surface")
            kind = semantics["surfaces"][label]["type"]
            if kind not in MATERIAL_COLORS:
                raise ValueError(f"Unsupported semantic surface {kind}")
            yield kind, _triangulate_surface(vertices, rings)


def convert(document, *, source_url, credit, credit_url, license_url):
    """Return GLB bytes and a georeferencing receipt. Input vertices stay in their native CRS."""
    header, features = _documents(document)
    if header.get("version") != "2.0" or header.get("type") != "CityJSON":
        raise ValueError("A CityJSON version 2.0 metadata header is required")
    crs = CRS.from_user_input(header["metadata"]["referenceSystem"])
    axes = crs.axis_info
    if [a.direction for a in axes] != ["east", "north", "up"] or any(
        a.unit_conversion_factor != 1 for a in axes
    ):
        raise ValueError(
            "Expected metric easting, northing and an explicit vertical datum"
        )
    transform = header["transform"]
    scale, translate = (
        np.asarray(transform[k], dtype=float) for k in ("scale", "translate")
    )
    if (
        any(v.shape != (3,) or not np.isfinite(v).all() for v in (scale, translate))
        or min(scale) <= 0
    ):
        raise ValueError("Invalid CityJSON quantization transform")
    material = {
        kind: trimesh.visual.material.PBRMaterial(
            name=kind, baseColorFactor=rgba, roughnessFactor=0.9
        )
        for kind, rgba in MATERIAL_COLORS.items()
    }
    scene = trimesh.Scene()
    counts = Counter()
    collapsed = defaultdict(Counter)
    seen = set()
    rows = []
    parents = set()
    origin = None
    for feature in features:
        raw = np.asarray(feature["vertices"], dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
            raise ValueError("Expected finite XYZ vertices per feature")
        world = raw * scale + translate
        if origin is None:
            origin = np.floor(world[0])
        local = (world - origin)[:, [0, 2, 1]]
        local[:, 2] *= -1
        for ident, obj in sorted(feature["CityObjects"].items()):
            if ident in seen:
                raise ValueError(f"Duplicate CityObject {ident}")
            seen.add(ident)
            if obj["type"] == "Building":
                parents.add(ident)
            if obj["type"] not in {"Building", "BuildingPart"}:
                continue
            used = [g for g in obj.get("geometry", []) if str(g["lod"]) == "2.2"]
            if not used:
                continue
            groups = defaultdict(list)
            for geometry in used:
                for kind, mesh in _surface_meshes(geometry, local):
                    if mesh is None:
                        collapsed[ident][kind] += 1
                        continue
                    groups[kind].append(mesh)
                    counts[kind] += 1
            for kind, sections in sorted(groups.items()):
                mesh = trimesh.util.concatenate(sections)
                if len(mesh.faces) > MAX_TRIANGLES:
                    raise ValueError(
                        f"{ident} {kind} exceeds the per-mesh Studio budget"
                    )
                mesh.visual = trimesh.visual.TextureVisuals(material=material[kind])
                name = f"{ident}_{kind}"
                scene.add_geometry(mesh, geom_name=name, node_name=name)
                rows.append(
                    {
                        "object": ident,
                        "parents": obj.get("parents", []),
                        "node": name,
                        "kind": kind,
                        "surfaces": len(sections),
                        "triangles": len(mesh.faces),
                    }
                )
    if not rows:
        raise ValueError("Source contained no supported LoD2.2 building solids")
    changes = "Selected LoD2.2, triangulated, assigned illustrative semantic colors and transformed to local glTF metre axes."
    meta = {
        "source_url": source_url,
        "credit": credit,
        "credit_url": credit_url,
        "license_url": license_url,
        "changes": changes,
        "source_crs": crs.to_string(),
        "origin_native_east_north_up_m": origin.tolist(),
        "glb_axes": ["east", "up", "south"],
    }

    def credits(tree):
        tree["asset"]["copyright"] = f"{credit} | {credit_url} | {license_url}"
        tree["asset"]["extras"] = meta

    content = trimesh.exchange.gltf.export_glb(
        scene, include_normals=True, tree_postprocessor=credits
    )
    bounds = scene.bounds
    native_bounds = bounds[:, [0, 2, 1]] * [1, -1, 1] + origin
    return content, {
        **meta,
        "source_crs_name": crs.name,
        "metres_per_stud": METERS_PER_STUD,
        "glb_metres_per_unit": 1,
        "native_bounds_m": [
            native_bounds.min(axis=0).tolist(),
            native_bounds.max(axis=0).tolist(),
        ],
        "local_bounds_m": bounds.tolist(),
        "source_building_count": len(parents),
        "surface_counts": dict(counts),
        **({"collapsed_source_faces": dict(collapsed)} if collapsed else {}),
        "nodes": rows,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "output", type=Path, help="Output .glb, with a sibling .json receipt"
    )
    for option in ("source-url", "credit", "credit-url", "license-url"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    receipt_path = args.output.with_suffix(".json")
    if args.output.suffix.lower() != ".glb" or args.input.resolve() in {
        receipt_path.resolve(),
        args.output.resolve(),
    }:
        parser.error(
            "Output must be a GLB and its sibling .json must differ from the source file"
        )
    raw = args.input.read_bytes()
    content, receipt = convert(
        json.loads(raw),
        source_url=args.source_url,
        credit=args.credit,
        credit_url=args.credit_url,
        license_url=args.license_url,
    )
    receipt["source_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    write_json(receipt_path, receipt)


if __name__ == "__main__":
    main()
