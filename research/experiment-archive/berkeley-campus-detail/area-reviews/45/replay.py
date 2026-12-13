"""Pack the seated Valley north portal relief and verify it against packed campus triangles."""
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
import xml.etree.ElementTree as ET

from benchmark_native import children_by_name, geometry_columns, virtual_blobs
from inspect_archive import ARCHIVE, BUILD, FEATURE, HERE, NATIVE, archive, depths, native, read, world_to_wall
from worldblox.studio_preview import pack_node, preview_document, write_preview

PHOTO = BUILD / "valley-photo/exterior.jpg"
SURVEY = "research/transfer/front-photo/valley.json"
TARGET = "r03_c02_r94099_0_0_0_building"
SOURCE = "https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
PLACE = HERE / "Valley Life Sciences North Portals.rbxlx"


def inside(mesh, low, high):
    return np.all(mesh.bounds[0] >= low) and np.all(mesh.bounds[1] <= high)


def footprint(triangles):
    projected = triangles[:, :, [0, 2]]
    polygons = shapely.polygons(projected)
    return shapely.union_all(polygons[shapely.area(polygons) > 1e-8])


def placement_overlap(placements, kits, origin, portals):
    rows = []
    for placement in placements:
        dx, dz = placement["along"]
        matrix = np.array([[dx, 0, -dz], [0, 1, 0], [dz, 0, dx]])
        scale = np.array([placement.get(key, 1) for key in ("widthScale", "heightScale", "depthScale")])
        triangles = np.concatenate(kits[placement["kit"]])
        world = (triangles * scale) @ matrix.T + placement["xyz"] + origin
        wall = trimesh.transform_points(world.reshape(-1, 3), world_to_wall()).reshape(-1, 3, 3)
        if wall[:, :, 1].max() < 2.7 or wall[:, :, 0].max() < 47.6 or wall[:, :, 0].min() > 59.2:
            continue
        silhouette = footprint(wall)
        overlap = [float(silhouette.intersection(portal).area) for portal in portals]
        if max(overlap) > 1e-5:
            rows.append({"id": placement["id"], "kit": placement["kit"], "projected_overlap_m2": overlap})
    return rows


def main():
    calibration = read(Path(SURVEY))
    photo_hash = hashlib.sha1(PHOTO.read_bytes()).hexdigest()
    assert photo_hash == calibration["photo_sha1"]
    entries = calibration["entries"]
    sources = read(ARCHIVE / "sources.json")
    canopies = sources["entrance_canopies"]["faces"]
    fits = [x for x in read(BUILD / "valley-photo/grilles.json") if x["accepted"]]
    origin, scale, current, placements, kits = native()
    assert scale == 0.28
    old = archive()
    parts = old["r03_c02_registered_bays"].split(only_watertight=False)
    ornaments = old["r03_c02_transom_grilles"].split(only_watertight=False)
    old_shell = old[TARGET]
    wall = current[TARGET + "-wall-finish"]
    selected, bars, measurements, outlines = [], [], [], []
    assert len(fits) == len(entries) == len(canopies) == 3
    for fit, entry, canopy in zip(fits, entries, canopies):
        s0, s1 = entry["station_m"]
        floor, head = entry["threshold_m"], entry["head_m"]
        canopy_top = canopy["top_m"]
        lo = [s0 - .086, 2.74, floor - .086]
        hi = [s1 + .086, 3.97, head + .086]
        detail = [body for body in parts if inside(body, lo, hi)]
        grille = [body for body in ornaments if len(body.faces) == 12 and inside(
            body, [s0 - .05, 2.74, canopy_top - .05], [s1 + .05, 3.2, head + .05])]
        assert len(detail) == 13 and len(grille) == len(fit["segments"]), (len(detail), len(grille))
        selected.extend(detail)
        bars.extend(grille)
        outlines.append(footprint(np.concatenate([body.triangles for body in detail])))
        px0, py0, px1, py1 = fit["extent"]
        np.testing.assert_allclose((px1 - px0) * calibration["x_m_per_pixel"], s1 - s0, atol=1e-10)
        measurements.append({
            "registration_pixels": [px0, py0, px1, py1],
            "jamb_width_m": s1 - s0, "jamb_width_studs": (s1 - s0) / scale,
            "transom_height_m": head - canopy_top, "door_height_m": canopy_top - .20 - floor,
            "canopy_projection_m": canopy["normal"][1] - canopy["shell_m"],
            "stations_m": [s0, s1], "grille_bars": len(grille),
        })
    assert len(selected) == 39 and len(bars) == 85
    groups = {"Valley-North-Portal-Relief": selected, "Valley-North-Transom-Grilles": bars}
    centerlines = np.array([body.bounds.mean(axis=0)[[0, 2]] for body in bars])
    # One central ray for each relief solid and each diagonal bar.
    portal_centers = np.array([body.bounds.mean(axis=0)[[0, 2]] for body in selected])
    stair_free = np.r_[portal_centers, centerlines]
    reference_wall = depths(old_shell, stair_free)
    actual_wall = depths(wall, stair_free)
    wall_hits = np.isfinite(actual_wall)
    proxy_depth = depths(current["Collision-" + TARGET], stair_free)
    np.testing.assert_allclose(proxy_depth, reference_wall, rtol=0, atol=.001)
    np.testing.assert_allclose(actual_wall[wall_hits], reference_wall[wall_hits], rtol=0, atol=.001)
    missing_visual = stair_free[~wall_hits]
    assert len(missing_visual) <= 1
    gap_probes = []
    portal_geometry = trimesh.util.concatenate(selected)
    for location in missing_visual:
        offsets = np.array([[x, z] for x in (-.10, -.05, 0, .05, .10)
                            for z in (-.10, -.05, 0, .05, .10)])
        neighbors = depths(wall, location + offsets)
        replay_neighbors = depths(portal_geometry, location + offsets)
        gap_probes.append({"station_elevation_m": location.tolist(),
                           "nearby_visual_hits": int(np.isfinite(neighbors).sum()),
                           "grid_probes": len(offsets), "grid_spacing_m": .05,
                           "replay_visual_hits": int(np.isfinite(replay_neighbors).sum())})
    bar_shape = trimesh.util.concatenate(bars)
    bar_front = depths(bar_shape, centerlines)
    assert (bar_front - proxy_depth[len(portal_centers):] > .03).all()
    portal_front = depths(portal_geometry, portal_centers)
    assert (portal_front - proxy_depth[:len(portal_centers)] > .015).all()

    conflicts = placement_overlap(placements, kits, origin, outlines)
    old_detail = {}
    for name, mesh in current.items():
        if name.endswith(("_mapped_doors", "_surveyed_wall_bands")):
            nearby = mesh.triangles[mesh.triangles[:, :, 1].min(axis=1) > 2.7]
            front = footprint(nearby)
            intersections = [front.intersection(outline) for outline in outlines]
            old_detail[name] = []
            for portal, intersection in enumerate(intersections):
                if intersection.area < 1e-8:
                    continue
                x0, y0, x1, y1 = intersection.bounds
                points = np.array([[x, y] for x in np.linspace(x0, x1, 31)
                                   for y in np.linspace(y0, y1, 31)])
                points = points[shapely.contains_xy(intersection, points[:, 0], points[:, 1])]
                margin = depths(portal_geometry, points) - depths(mesh, points)
                assert len(margin) > 0 and np.isfinite(margin).all()
                old_detail[name].append({
                    "portal_index": portal, "overlap_m2": float(intersection.area),
                    "interior_depth_checks": len(margin), "old_detail_in_front_count": int((margin < 0).sum()),
                    "replay_minus_old_depth_m": [float(margin.min()), float(margin.max())],
                })


    native_manifest = read(NATIVE / "Rebuilt/geometry/manifest.json")
    tile, = [row for row in native_manifest["tiles"] if row["id"] == "r03_c02"]
    assert read(HERE / "photo-registration.json") == calibration
    new_fits = read(HERE / "photo-grille-fit.json")
    old_fits = read(BUILD / "valley-photo/grilles.json")
    assert [fit["accepted"] for fit in new_fits] == [fit["accepted"] for fit in old_fits]
    for old_fit, new_fit in zip(old_fits, new_fits):
        np.testing.assert_array_equal(old_fit["segments"], new_fit["segments"])
    to_native = np.linalg.inv(world_to_wall())
    to_native[:3, 3] -= origin
    title = PLACE.stem
    root, payload, arrays, images, metadata = preview_document(title, scale)
    metadata["sources"] = [{"file": SOURCE, "sha1": photo_hash, "author": "Daniel L. Lu (dllu)",
                            "license": LICENSE, "variant": "P195 archive, three north portals"}]
    bounds = []
    native_meshes = {}
    for name, bodies in groups.items():
        mesh = trimesh.util.concatenate(bodies)
        native_meshes[name] = mesh.copy().apply_transform(to_native)
        bounds.extend(pack_node(to_native, mesh, {"vertex_colors": mesh.visual.vertex_colors},
                                np.zeros(3), scale, arrays, images, metadata, name, None))
    write_preview(root, payload, metadata, bounds, PLACE)
    glb = trimesh.Scene()
    for name, mesh in native_meshes.items():
        glb.add_geometry(mesh, node_name=name, geom_name=name)
    glb_path = HERE / "valley-north-portals-assembled.glb"
    glb_path.write_bytes(glb.export(file_type="glb"))
    loaded_glb = trimesh.load_scene(glb_path, process=False)
    for name, expected in native_meshes.items():
        matrix, geometry = loaded_glb.graph[name]
        actual = loaded_glb.geometry[geometry].copy().apply_transform(matrix)
        np.testing.assert_allclose(actual.triangles, expected.triangles, rtol=0, atol=.00003)

    packed_root = ET.parse(PLACE).getroot()
    packed = children_by_name(children_by_name(children_by_name(packed_root)["ReplicatedStorage"])["WorldbloxPreview"])
    blobs = virtual_blobs(packed["Geometry"])
    decoded = json.loads(packed["manifest"].findtext('Properties/string[@name="Value"]'))
    assert decoded["metersPerStud"] == scale
    max_error = 0.
    total = 0
    for part in decoded["meshes"]:
        xyz = geometry_columns(part, blobs[part["key"]])[0].astype(np.float64)
        result = (xyz + part["center"]) * scale
        expected = native_meshes[part["node"]].triangles
        assert result.shape == expected.shape
        delta = np.linalg.norm(result - expected, axis=2)
        assert delta.max() < .00002
        max_error = max(max_error, float(delta.max()))
        total += len(result)

    report = {
        "area": 45, "feature": FEATURE, "scope": "North forecourt, three portal/canopy/transom assemblies",
        "status": "validated-local-replay", "patch": PLACE.name, "assembled_meters_glb": glb_path.name,
        "native_host": str(NATIVE),
        "archive": str(ARCHIVE), "archive_trials": "P177–181, P192–195",
        "source": {"url": SOURCE, "author": "Daniel L. Lu (dllu)", "date": "2017-07-01",
                   "sha1": photo_hash, "license": LICENSE, "derived_work": "P195 reconstructed relief subset"},
        "measurements": measurements,
        "transform": {"frame": "station, outward depth, elevation", "meters_per_stud": scale,
                      "world_to_wall": world_to_wall().tolist(),
                      "native_origin_east_up_south_m": origin.tolist(),
                      "native_tile": tile["id"],
                      "native_tile_translation_in_assembled_m": tile["translation_in_assembled_m"],
                      "wall_to_native_assembled_m": to_native.tolist(),
                      "wall_to_native_assembled_studs": (np.diag([1/scale, 1/scale, 1/scale, 1]) @ to_native).tolist(),
                      "additional_translation_or_rotation": None},
        "approved_shell_cuts": [], "approved_baked_detail_cuts": [], "candidate_suppressions": conflicts, "existing_baked_overlap_m2": old_detail,
        "checks": {"host_depth_probes": len(stair_free),
                   "max_archive_native_wall_gap_m": float(abs(actual_wall[wall_hits]-reference_wall[wall_hits]).max()),
                   "visual_hits": int(wall_hits.sum()), "visual_gap_probes": gap_probes,
                   "max_archive_proxy_depth_gap_m": float(abs(proxy_depth-reference_wall).max()),
                   "grille_center_probes": len(centerlines), "minimum_grille_to_shell_clearance_m":
                       float((bar_front-proxy_depth[len(portal_centers):]).min()),
                   "packed_triangles": total, "max_packed_corner_error_m": max_error,
                   "photo_registration_exact": True,
                   "detected_grille_segments_exact": True,
                   "same_image_holdout_correlations":
                       [fit["held_correlation"] for fit in fits if fit["donor"] != fit["index"]],
                   "older_canopy_median_absolute_height_errors_m":
                       [p["older_median_abs_height_error_m"] for p in canopies]},
        "limits": ["Sealed relief. The photo does not resolve recesses or hidden surfaces.",
                   "No stairs, old archive shell, other bays or fluted pier geometry shipped.",
                   "One photo calibrates the openings. The older airborne canopy points do not grade opening corners.",
                   "Studio, walkability and campus integration were unrun."],
    }
    (HERE / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{total} triangles. {len(stair_free)} host probes. Max packed corner error {max_error:.3g} m.")
    print("Placement conflicts:", conflicts)
    print("Baked overlap:", old_detail)


if __name__ == "__main__":
    main()
