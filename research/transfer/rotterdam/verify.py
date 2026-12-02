"""Verify exported faces and metric registration against the regional and single-building responses."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh
from pyproj import Transformer
from scipy.spatial import cKDTree

from worldblox.export import write_json


def source_positions(data):
    header = data["metadata"]["transform"]
    result = defaultdict(list)
    for feature in data.get("features", []) or [data["feature"]]:
        pts = np.asarray(feature["vertices"]) * header["scale"] + header["translate"]
        for ident, obj in feature["CityObjects"].items():
            for geo in obj.get("geometry", []):
                if geo["lod"] != "2.2":
                    continue
                sem = geo["semantics"]
                for shell, labels in zip(geo["boundaries"], sem["values"], strict=True):
                    for rings, label in zip(shell, labels, strict=True):
                        kind = sem["surfaces"][label]["type"]
                        result[f"{ident}_{kind}"].extend(pts[np.concatenate(rings)])
    return {k: np.unique(v, axis=0) for k, v in result.items()}


def run(directory):
    path = Path(directory)

    def read(file):
        return json.loads((path / file).read_bytes())

    doc, single, receipt = (
        read(f) for f in ("rotterdam.json", "single-feature.json", "buildings.json")
    )
    scene = trimesh.load(path / "buildings.glb", force="scene", process=False)
    assert (
        receipt["sha256"] == sha256((path / "buildings.glb").read_bytes()).hexdigest()
    )
    assert (
        receipt["source_sha256"]
        == sha256((path / "rotterdam.json").read_bytes()).hexdigest()
    )
    origin = np.asarray(receipt["origin_native_east_north_up_m"])
    positions = source_positions(doc)
    assert set(positions) == set(scene.graph.nodes_geometry)
    direct = source_positions(single)
    assert direct and set(direct) <= set(positions)
    errors, direct_errors, coverage, roundtrip_bounds, triangles, slopes = (
        [],
        [],
        [],
        [],
        0,
        [],
    )
    downward_roof_areas = []
    for name, ref in positions.items():
        trans, geom = scene.graph[name]
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(trans)
        assert mesh.visual.material.name == name.rsplit("_", 1)[-1]
        if name.endswith("RoofSurface"):
            vertical = mesh.face_normals[:, 1]
            slopes.extend(np.rad2deg(np.arccos(np.clip(abs(vertical), 0, 1))))
            downward_roof_areas.extend(mesh.area_faces[vertical < 0])
        mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1] + origin
        triangles += len(mesh.faces)
        errors.append(cKDTree(ref).query(mesh.vertices, k=1)[0].max())
        # Collinear ring vertices may be omitted by triangulation, but must remain on the surface.
        coverage.append(trimesh.proximity.closest_point(mesh, ref)[1].max())
        if name in direct:
            direct_errors.append(
                cKDTree(direct[name]).query(mesh.vertices, k=1)[0].max()
            )
        roundtrip_bounds.append(mesh.bounds)
    limit = 0.002  # two source quantization units (millimetres)
    assert max(errors + coverage + direct_errors) < limit
    expected_points = np.concatenate(list(positions.values()))
    expected = np.vstack((expected_points.min(0), expected_points.max(0)))
    bounds = np.vstack(
        (np.min(roundtrip_bounds, axis=(0, 1)), np.max(roundtrip_bounds, axis=(0, 1)))
    )
    max_bound_error = abs(bounds - expected).max()
    assert max_bound_error < limit
    assert np.allclose(scene.bounds, receipt["local_bounds_m"], rtol=0, atol=0.00001)
    attrs = [f["CityObjects"][f["id"]]["attributes"] for f in doc["features"]]
    to_wgs84 = Transformer.from_crs(28992, 4326, always_xy=True)
    xy_corners = np.array(np.meshgrid(*expected[:, :2].T)).reshape(2, -1)
    lon, lat = to_wgs84.transform(*xy_corners)
    validator = read("gltf-validation.json")
    assert validator["issues"]["numErrors"] == validator["issues"]["numWarnings"] == 0
    return {
        "source_url": receipt["source_url"],
        "credit": receipt["credit"],
        "credit_url": receipt["credit_url"],
        "license_url": receipt["license_url"],
        "changes": receipt["changes"],
        "source_bytes_sha256": receipt["source_sha256"],
        "glb_sha256": receipt["sha256"],
        "bytes": (path / "buildings.glb").stat().st_size,
        "returned_buildings": len(attrs),
        "returned_cityobjects": sum(len(f["CityObjects"]) for f in doc["features"]),
        "exported_parts": len({p["object"] for p in receipt["nodes"]}),
        "semantic_nodes": len(scene.graph.nodes_geometry),
        "semantic_polygons": receipt["surface_counts"],
        "triangles": triangles,
        "roof_triangle_plane_slope_range_deg": [min(slopes), max(slopes)],
        "downward_roof_triangle_count": len(downward_roof_areas),
        "downward_roof_triangle_total_area_m2": sum(downward_roof_areas),
        "native_bounds_east_north_NAP_height_m": expected.tolist(),
        "bounds_wsen": [min(lon), min(lat), max(lon), max(lat)],
        "origin_native_east_north_up_m": origin.tolist(),
        "local_extents_east_up_south_m": scene.extents.tolist(),
        "extents_in_project_studs": (
            scene.extents / receipt["metres_per_stud"]
        ).tolist(),
        "source_point_cloud_identifiers": sorted({a["b3_pw_bron"] for a in attrs}),
        "source_years": sorted({a["b3_pw_datum"] for a in attrs}),
        "source_lod22_rmse_m_min_median_max": np.quantile(
            [a["b3_rmse_lod22"] for a in attrs], [0, 0.5, 1]
        ).tolist(),
        "roundtrip_max_native_bounds_delta_m": max_bound_error,
        "max_export_vertex_to_source_vertex_m": max(errors),
        "max_source_ring_vertex_to_export_face_m": max(coverage),
        "single_feature_url": "https://api.3dbag.nl/collections/pand/items/"
        + single["feature"]["id"],
        "single_feature_bytes_sha256": sha256(
            (path / "single-feature.json").read_bytes()
        ).hexdigest(),
        "single_feature_max_export_vertex_to_remote_m": max(direct_errors),
        "single_feature_nodes": len(direct_errors),
        "validator": validator["validatorVersion"],
        "gltf_errors": 0,
        "gltf_warnings": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    write_json(args.receipt, run(args.build))
