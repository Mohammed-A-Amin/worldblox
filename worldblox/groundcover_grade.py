"""Measure mapped lawns, meadows and pitches on the loaded assembly."""

from collections import Counter, defaultdict

import numpy as np
import shapely
import trimesh

from .street_review import BURIAL_TOLERANCE_M, surface_heights


def _kind(feature):
    if feature.kind not in {"area", "grove"}:
        return None
    tags = feature.tags
    if tags.get("leisure") == "pitch":
        return "pitch"
    if tags.get("landuse") == "meadow":
        return "meadow"
    if tags.get("landuse") == "grass" or tags.get("natural") == "grassland":
        return "grass"
    return "other_mapped_grass_material" if feature.material == "grass" else None


def _layers(scene, tile, materials):
    layers = defaultdict(list)
    prefix = tile.key + "_"
    for n in scene.graph.nodes_geometry:
        if not n.startswith(prefix):
            continue
        material, _, batch = n[len(prefix) :].rpartition("_")
        if material not in materials or not batch.isdecimal():
            continue
        matrix, geom = scene.graph[n]
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(matrix)
        layers[material].append(mesh)
    return layers


def _actual_surface(layers, xy, sample_rgb):
    """Nearest downward intersections and embedded base-color texels at actual UVs."""
    height = np.full(len(xy), np.nan)
    rgb = np.full((len(xy), 3), np.nan)
    rays = np.zeros((len(xy), 3))
    rays[:, 1] = -1
    for mesh in layers:
        origins = np.column_stack(
            (xy[:, 0], np.full(len(xy), mesh.bounds[1, 1] + 1), xy[:, 1])
        )
        faces, indices, points = mesh.ray.intersects_id(
            origins, rays, multiple_hits=False, return_locations=True
        )
        higher = ~np.isfinite(height[indices]) | (points[:, 1] > height[indices])
        indices, faces, points = indices[higher], faces[higher], points[higher]
        height[indices] = points[:, 1]
        rgb[indices] = np.nan
        if not sample_rgb or not len(indices) or mesh.visual.kind != "texture":
            continue
        image = getattr(mesh.visual.material, "baseColorTexture", None)
        if image is None or mesh.visual.uv is None:
            continue
        pixels = np.asarray(image.convert("RGB"))
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], points)
        uv = (bary[:, :, None] * mesh.visual.uv[mesh.faces[faces]]).sum(axis=1)
        # Trimesh presents bottom-left UVs and a top-first PIL image.
        rows = np.clip(
            np.floor((1 - uv[:, 1]) * pixels.shape[0]).astype(int),
            0,
            pixels.shape[0] - 1,
        )
        cols = np.clip(
            np.floor(uv[:, 0] * pixels.shape[1]).astype(int), 0, pixels.shape[1] - 1
        )
        rgb[indices] = pixels[rows, cols]
    return height, rgb


def _stats(counts, errors):
    return {
        **counts,
        "coverage_of_mapped_positions": counts["material_hits"]
        / counts["mapped_positions"]
        if counts["mapped_positions"]
        else None,
        "texture_samples_compared": len(errors),
        "median_texture_rgb_mae_0_255": float(np.median(errors))
        if len(errors)
        else None,
        "p90_texture_rgb_mae_0_255": float(np.quantile(errors, 0.9))
        if len(errors)
        else None,
    }


def _zero_counts():
    return Counter(
        clipped_mapped_area_m2=0.0,
        mapped_positions=0,
        material_hits=0,
        at_or_above_ground=0,
    )


def grade_groundcover(scenery, tile, samples, scene, ground_mesh, origin, survey):
    groups = defaultdict(list)
    mapped_grass = np.zeros(len(samples), bool)
    for i in scenery.index.query(tile.polygon, predicate="intersects"):
        f = scenery.features[i]
        if f.material == "grass":
            mapped_grass |= shapely.intersects_xy(f.geometry, *samples.T)
        kind = _kind(f)
        if kind:
            shape = f.geometry.intersection(tile.polygon)
            groups[kind, f.material].extend(
                p for p in shapely.get_parts(shape) if p.area > 0
            )
    layers = _layers(scene, tile, {"grass"} | {material for _, material in groups})
    exported_grass = np.zeros(len(samples), bool)
    for mesh in layers["grass"]:
        exported_grass |= np.isfinite(surface_heights(mesh, samples - origin[[0, 2]]))
    extent = Counter(
        lattice_positions=len(samples),
        mapped_grass_positions=int(mapped_grass.sum()),
        exported_grass_positions=int(exported_grass.sum()),
        exported_outside_mapped_grass=int((exported_grass & ~mapped_grass).sum()),
        mapped_grass_without_export=int((mapped_grass & ~exported_grass).sum()),
    )
    counts = defaultdict(_zero_counts)
    errors = defaultdict(list)
    for (kind, material), shapes in groups.items():
        if not shapes:
            continue
        area = shapely.union_all(shapes)
        selected = np.zeros(len(samples), bool)
        supplement = []
        for p in shapely.get_parts(area):
            hit = shapely.contains_xy(p, *samples.T)
            if not hit.any():
                supplement.append(p.representative_point().coords[0])
            selected |= hit
        xy = np.array([*samples[selected], *supplement])
        local = xy - origin[[0, 2]]
        compare = "naip" in survey.provenance
        heights, rgb = _actual_surface(layers[material], local, compare)
        ground = surface_heights(ground_mesh, local)
        counts[kind].update(
            clipped_mapped_area_m2=area.area,
            mapped_positions=len(xy),
            material_hits=int(np.isfinite(heights).sum()),
            at_or_above_ground=int((heights >= ground - BURIAL_TOLERANCE_M).sum()),
        )
        if compare:
            valid = np.isfinite(rgb).all(axis=1)
            if np.any(valid):
                src = survey.color(*xy[valid].T).astype(float)
                # Survey RGB encodes nodata as zero, as does the band reader.
                ok = (src != 0).any(axis=1)
                errors[kind].extend(
                    np.abs(rgb[valid][ok] - src[ok]).mean(axis=1).tolist()
                )
    return counts, errors, extent


def summarize_groundcover(counts, errors, extent):
    summed = _zero_counts()
    for count in counts.values():
        summed.update(count)
    return {
        **_stats(summed, [v for seq in errors.values() for v in seq]),
        "grass_material_horizontal_extent": dict(extent),
        "by_mapped_use": {k: _stats(v, errors.get(k, [])) for k, v in counts.items()},
    }
