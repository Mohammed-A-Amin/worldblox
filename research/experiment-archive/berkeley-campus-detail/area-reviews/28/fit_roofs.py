"""Replace only the selected native roof-finish nodes with locally surveyed roof meshes."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import shapely
import trimesh

from probe import BASES, IDS, OUT, load_roofs, read, roof_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers

SEAM_WIDTH = 2.0
AERIAL_PIXEL_M = 0.50
# Conservative elevation bounds exclude at-grade returns and canopy spikes.
HEIGHT_LIMITS = {"w24024508": (99.5, 117.0), "r21101411": (104.5, 118.5)}
# NAIP-localized polygons in the shared east/south metre frame.
ZONES = {
    "w24024508": {
        "west_low_strip": [(690,334),(693,333),(704,372),(701,374)],
        "raised_central_cap": [(713,336),(718,334),(729,368),(725,369)],
        "east_red_perimeter_pitch": [(722,327),(727,325),(737,362),(733,365)],
    },
    "r21101411": {
        "north_reading_room_ridge": [(625,335),(679,319),(680,323),(626,339)],
        "central_pyramidal_roof": [(654,366),(669,361),(674,377),(658,382)],
        "low_deck_west_of_central_roof": [(641,362),(645,361),(652,387),(648,388)],
    },
}


def roof_footprint(mesh):
    return shapely.union_all(shapely.polygons(mesh.triangles[:, :, [0, 2]]))


def base_heights(mesh, xy, outline):
    values = mesh_heights(mesh, xy)
    missing = ~np.isfinite(values)
    if missing.any():
        # Rounded output vertices on the wall seam can land micrometres outside a face.
        inner = outline.buffer(-0.0001)
        boundary = shapely.shortest_line(shapely.points(xy[missing]), inner)
        nearest_inside = shapely.get_coordinates(shapely.get_point(boundary, 1))
        assert np.max(np.linalg.norm(xy[missing] - nearest_inside, axis=1)) < 0.001
        values[missing] = mesh_heights(mesh, nearest_inside)
    assert np.isfinite(values).all()
    return values


def primary_samples(ident, footprint, survey, lidar):
    xy, heights = lidar.surface_observations(footprint.bounds)
    low, high = HEIGHT_LIMITS[ident]
    usable = shapely.contains_xy(footprint.buffer(-0.9), *xy.T)
    usable &= (heights >= low) & (heights <= high)
    usable &= lidar.roof_support(*xy.T)
    # Near-infrared rejects vegetation while retaining shadowed roof finishes.
    red = survey.color(*xy.T)[:, 0].astype(float)
    nir = survey.nir(*xy.T).astype(float)
    usable &= (nir + red > 0) & (nir - red < 0.36 * (nir + red))
    return xy[usable], heights[usable]


def triangulation(footprint, supports):
    perimeter = shapely.get_coordinates(shapely.segmentize(footprint.boundary, 1.0))
    vertices = np.unique(np.vstack([perimeter, supports]), axis=0)
    faces = shapely.delaunay_triangles(shapely.MultiPoint(vertices))
    polygons = shapely.get_parts(faces)
    within = shapely.covers(footprint, polygons)
    intersecting = ~within & shapely.intersects(footprint, polygons)
    clipped = shapely.intersection(polygons[intersecting], footprint)
    clipped = clipped[shapely.area(clipped) > 1e-9]
    triangles = [*polygons[within]]
    for portion in clipped:
        triangles.extend(shapely.get_parts(shapely.constrained_delaunay_triangles(portion)))
    triangles = shapely.orient_polygons(triangles, exterior_cw=True)
    triangles = np.asarray([np.asarray(triangle.exterior.coords)[:3] for triangle in triangles])
    return triangles


def fit(ident, old_roof, footprint, survey, lidar):
    xy, heights = primary_samples(ident, footprint, survey, lidar)
    assert len(xy) > 1000
    flat = triangulation(footprint, xy)
    vertices, indices = np.unique(flat.reshape(-1, 2).round(8), return_inverse=True, axis=0)
    baseline = base_heights(old_roof, vertices, footprint)
    fitted = LinearNDInterpolator(xy, heights)(vertices)
    missing = ~np.isfinite(fitted)
    fitted[missing] = heights[cKDTree(xy).query(vertices[missing])[1]]
    distance = shapely.distance(footprint.boundary, shapely.points(vertices))
    weight = np.minimum(distance / SEAM_WIDTH, 1.0)
    result = np.c_[vertices[:, 0], baseline + weight * (fitted - baseline), vertices[:, 1]]
    faces = indices.reshape(-1, 3)
    # The clipped outline can leave microscopic wedges that collapse in a float32 GLB.
    usable = shapely.area(shapely.polygons(result[faces][:, :, [0, 2]])) > 0.00001
    return trimesh.Trimesh(result, faces[usable], process=False), len(xy)


def attach_texture(mesh, survey):
    (west, _, north), (east, _, south) = mesh.bounds
    width, height = (np.ceil(np.array([east-west, south-north])/AERIAL_PIXEL_M)).astype(int)
    x = west + (np.arange(width)+0.5)*(east-west)/width
    z = north + (np.arange(height)+0.5)*(south-north)/height
    x, z = np.meshgrid(x, z)
    image = Image.fromarray(survey.color(x, z), "RGB")
    u = (mesh.vertices[:, 0]-west)/(east-west)
    v = (south-mesh.vertices[:, 2])/(south-north)
    material = trimesh.visual.material.PBRMaterial(
        name="USDA NAIP May 2022 RGB roof appearance",
        baseColorTexture=image, metallicFactor=0., roughnessFactor=0.85,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=np.c_[u, v], material=material)


def grade(predicted, observed):
    hit = np.isfinite(predicted)
    error = predicted[hit] - observed[hit]
    return {
        "eligible": int(len(observed)), "hit": int(hit.sum()),
        "mae_m": float(np.mean(abs(error))), "p90_m": float(np.quantile(abs(error), 0.9)),
        "median_signed_m": float(np.median(error)),
        "within_0_5m": int(np.count_nonzero(abs(error) <= 0.5)),
    }


def evaluate(ident, footprint, old, stock, patch, lidar, trees, offset):
    inner = footprint.buffer(-0.75)
    xy = raster_centers(inner.bounds, 1., (0.5, 0.5))
    xy = xy[shapely.contains_xy(inner, *xy.T)]
    prior = lidar.reference_surface(*xy.T)
    keep = np.isfinite(prior) & (prior > lidar.ground(*xy.T) + 1.4)
    keep &= lidar.roof_support(*xy.T) & ~shapely.intersects_xy(trees, *xy.T)
    xy, prior = xy[keep], prior[keep] - offset
    heights = {key: mesh_heights(mesh, xy) for key, mesh in
               [("complete", old), ("p516", stock), ("patch", patch)]}
    assert all(np.isfinite(values).all() for values in heights.values())
    result = {key: grade(values, prior) for key, values in heights.items()}
    assert result["patch"]["p90_m"] < result["complete"]["p90_m"]
    prior_residual = heights["complete"] - prior
    result["baseline_errors_ge_5m"] = {
        "native_too_high": int(np.count_nonzero(prior_residual >= 5)),
        "native_too_low": int(np.count_nonzero(prior_residual <= -5)),
    }
    result["naip_localized_zones"] = {}
    for name, corners in ZONES[ident].items():
        region = shapely.Polygon(corners)
        mask = shapely.contains_xy(region, *xy.T)
        assert mask.sum() >= 8, name
        row = {key: grade(values[mask], prior[mask]) for key, values in heights.items()}
        row["median_elevations_m_navd88"] = {
            key: float(np.median(values[mask])) for key, values in
            (("complete", heights["complete"]), ("patch", heights["patch"]), ("2018_19_aligned", prior),
             ("2021", lidar.surface(*xy.T)))
        }
        row["screening_polygon_east_south_m"] = corners
        result["naip_localized_zones"][name] = row
    return result


def verify_mesh(patch, old, outline, retained):
    triangles = shapely.polygons(patch.triangles[:, :, [0, 2]])
    union = shapely.union_all(triangles)
    outside = union.difference(outline).area
    missing = outline.difference(union).area
    duplicate = shapely.area(triangles).sum() - union.area
    boundary = shapely.distance(outline.boundary, shapely.points(patch.vertices[:, [0, 2]])) < 0.0001
    seam = patch.vertices[boundary]
    gap = np.max(abs(seam[:, 1] - base_heights(old, seam[:, [0, 2]], outline)))
    centres = patch.triangles_center
    obstruction = mesh_heights(retained, centres[:, [0, 2]]) - centres[:, 1]
    buried = np.count_nonzero(obstruction >= -0.01)
    assert min(patch.face_normals[:, 1]) > 0
    assert outside < 0.01 and missing < 0.01 and abs(duplicate) < 0.01
    assert len(seam) > 100 and gap < 0.001
    assert buried == 0
    return {
        "roof_triangles": len(patch.faces), "footprint_m2": outline.area,
        "outside_m2": outside, "missing_m2": missing, "overlap_m2": duplicate,
        "seam_vertices": len(seam), "max_seam_height_gap_m": float(gap),
        "triangle_centres_occluded_by_retained_selected_meshes": int(buried),
        "minimum_upward_normal_component": float(min(patch.face_normals[:, 1])),
    }


def main():
    manifest, native = load_roofs(BASES[0])
    _, p516 = load_roofs(BASES[1])
    refined_path = BASES[0].with_name("refined")
    refined_manifest, refined = load_roofs(refined_path)
    assert manifest["assembled_origin_east_up_south_m"] == refined_manifest["assembled_origin_east_up_south_m"]
    assert manifest["meters_per_stud"] == refined_manifest["meters_per_stud"]
    for ident in IDS:
        assert native[ident].keys() == refined[ident].keys()
        for node, mesh in native[ident].items():
            np.testing.assert_array_equal(mesh.vertices, refined[ident][node].vertices)
            np.testing.assert_array_equal(mesh.faces, refined[ident][node].faces)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    grid = Grid(manifest["bounds_wsen"])
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
    lidar = prepare_survey(grid, Path(".cache/worldblox"), source="alameda", imagery=False)
    features, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
    mapped = {ident: polygon for ident, polygon, _ in features if ident in IDS}
    trees = shapely.union_all([item.geometry for item in scenery.features if item.kind in {"tree", "grove"}])
    history = {item["id"]: item["independent_roof"]["older_minus_primary_ground_m"]
               for item in read(Path("build/berkeley-release-replay/buildings.json"))["features"]
               if item["id"] in IDS}
    manifest_rows = {}
    scene = trimesh.Scene()
    for ident in IDS:
        old = roof_mesh(native[ident])
        footprint = roof_footprint(old)
        assert footprint.symmetric_difference(mapped[ident]).area < 0.004
        patch, training_count = fit(ident, old, footprint, survey, lidar)
        attach_texture(patch, survey)
        patch.apply_translation(-origin)
        scene.add_geometry(patch, node_name=ident, geom_name=ident)
        manifest_rows[ident] = {"training_2021_cells": training_count}

    out = OUT / "library-roof-replacements.glb"
    scene.export(out)
    loaded = trimesh.load(out, force="scene", process=False)
    for ident in IDS:
        old = roof_mesh(native[ident])
        footprint = roof_footprint(old)
        stock = roof_mesh(p516[ident])
        matrix, geometry = loaded.graph[ident]
        patch = loaded.geometry[geometry].copy().apply_transform(matrix).apply_translation(origin)
        assert patch.visual.uv is not None and patch.visual.material.baseColorTexture is not None
        prefix = f"r02_c04_{ident}_0_0_0_building"
        collision = native[ident][f"Collision-{prefix}"]
        collision_top = np.flatnonzero(collision.face_normals[:, 1] > 0.5)
        assert len(collision_top) == len(old.faces)
        retained_collision = collision.copy().update_faces(collision.face_normals[:, 1] <= 0.5)
        retained = trimesh.util.concatenate([
            *(mesh for name, mesh in native[ident].items()
              if not name.startswith("Collision-") and name != prefix + "-roof-finish"),
            retained_collision, roof_mesh(native[next(other for other in IDS if other != ident)]),
        ])
        manifest_rows[ident].update(
            remove_visual=prefix+"-roof-finish", collision_node=f"Collision-{prefix}",
            remove_collision_face_indices=collision_top.tolist(),
            add_replacement_to_collision=True,
            packed_geometry_check=verify_mesh(patch, old, footprint, retained),
            independent_holdout=evaluate(ident, mapped[ident], old, stock, patch, lidar, trees, history[ident]),
            holdout_ground_offset_m=history[ident],
        )
        print(ident, manifest_rows[ident]["independent_holdout"]["complete"],
              manifest_rows[ident]["independent_holdout"]["patch"], flush=True)

    result = {
        "selected_complete_and_refined_nodes_equal": sorted(node for group in native.values() for node in group),
        "glb": out.name, "positions": "east, up, south metres relative to assembled origin",
        "assembled_origin_east_up_south_m": origin.tolist(),
        "meters_per_stud": manifest["meters_per_stud"], "bounds_wsen": manifest["bounds_wsen"],
        "geometry_frame": "absolute survey coordinates = GLB positions + origin; Roblox studs = GLB positions / 0.28",
        "method": "Supported 1 m 2021 LiDAR cells triangulated within the exact existing roof outline, "
                  "blended into the original roof in the outer 2 m for attachment. "
                  "NAIP RGB is projected as a roof texture. No holdout surface values enter geometry.",
        "sources": survey.provenance,
        "buildings": manifest_rows,
    }
    (OUT / "roof-patch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
