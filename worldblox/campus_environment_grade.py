"""Measure terrain, routes, vegetation and water on a complete exported assembly."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
import trimesh

from .grid import Grid
from .groundcover_grade import grade_groundcover, summarize_groundcover
from .street_review import (
    BURIAL_TOLERANCE_M,
    SPACING_M,
    classify,
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)
from .survey import prepare_survey

SAMPLE_M = 4.0
EYE_M = 1.65


def _lattice(bounds):
    """Four-meter lattice at 1 m LiDAR cell centers, half-open on shared edges."""

    def axis(low, high):
        first = 0.5 + SAMPLE_M * np.ceil((low - 0.5) / SAMPLE_M)
        values = np.arange(first, high, SAMPLE_M)
        return values if len(values) else np.array([(low + high) * 0.5])

    x, z = np.meshgrid(axis(bounds[0], bounds[2]), axis(bounds[1], bounds[3]))
    return np.column_stack((x.ravel(), z.ravel()))


def _residuals(delta):
    delta = np.asarray(delta)
    delta = delta[np.isfinite(delta)]
    return {
        "compared_samples": len(delta),
        "median_absolute_m": float(np.median(np.abs(delta))) if len(delta) else None,
        "p90_absolute_m": float(np.quantile(np.abs(delta), 0.90))
        if len(delta)
        else None,
        "median_signed_m": float(np.median(delta)) if len(delta) else None,
    }


def _source_ids(src):
    if "snapshot_sha256" in src:
        return {"global_snapshot_sha256": src["snapshot_sha256"]}
    return {
        key: src[key].get("snapshot_manifest_sha256") or src[key]["sha256"]
        for key in ("primary_lidar", "evaluation_only_lidar", "naip")
    }


def _terrain_vegetation(samples, ground_mesh, foliage_mesh, survey, origin):
    x, z = samples.T
    in_model = samples - origin[[0, 2]]
    ground = surface_heights(ground_mesh, in_model) + origin[1]
    crown = surface_heights(foliage_mesh, in_model) + origin[1]
    primary = survey.ground(x, z)
    ref_ground = survey.reference_ground(x, z)
    ref_top = survey.reference_surface(x, z)
    # Tall green returns with a fixed held-out flight and a separate imagery date.
    # Below-canopy class-2 observations can be absent, so heights use local modeled grade.
    red = survey.color(x, z)[:, 0].astype(float)
    nir = survey.nir(x, z)
    eligible = np.zeros(len(x), dtype=bool)
    proxy = eligible.copy()
    if nir is not None:
        nir = np.asarray(nir, dtype=float)
        band_valid = (nir + red) > 0
        eligible = np.isfinite(ref_top) & np.isfinite(primary) & band_valid
        proxy = (
            eligible
            & ((ref_top - primary) >= 2.0)
            & ((nir - red) / np.maximum(nir + red, 1) >= 0.35)
        )
    mesh_crown = np.isfinite(crown) & np.isfinite(ground) & ((crown - ground) >= 2.0)
    hits = proxy & mesh_crown
    land = {
        "grid_samples": len(x),
        "exported_ground_hits": int(np.isfinite(ground).sum()),
        "reference_ground_samples": int(np.isfinite(ref_ground).sum()),
        "input_ground_samples": int(np.isfinite(primary).sum()),
    }
    canopy = {
        "proxy_assessable_samples": int(eligible.sum()),
        "tall_green_reference_samples": int(proxy.sum()),
        "exported_crown_hits": int(mesh_crown.sum()),
        "matched_crown_samples": int(hits.sum()),
        "reference_without_exported_crown": int((proxy & ~mesh_crown).sum()),
        "exported_crown_outside_reference_proxy": int(
            (eligible & ~proxy & mesh_crown).sum()
        ),
    }
    residual = {
        "independent_ground": ground - ref_ground,
        "input_ground": ground - primary,
        "matched_crown": crown[hits] - ref_top[hits],
    }
    return land, canopy, residual, ground


def _water_and_trees(scenery, tile, grid, samples, surfaces, origin):
    region = tile.polygon
    water_shapes = []
    tree_centers = []
    for i in scenery.index.query(region, predicate="intersects"):
        feature = scenery.features[i]
        if feature.kind == "tree":
            x, z = feature.geometry.x, feature.geometry.y
            if (
                region.covers(feature.geometry)
                and (x < tile.bounds[2] or tile.col + 1 == grid.cols)
                and (z < tile.bounds[3] or tile.row + 1 == grid.rows)
            ):
                tree_centers.append((x, z))
        elif feature.material == "water":
            clipped = feature.geometry.intersection(region)
            for geom in shapely.get_parts(clipped):
                if geom.geom_type in ("Polygon", "MultiPolygon") and geom.area > 0:
                    water_shapes.append(geom)
    # A narrow creek or pond can fall entirely between regular lattice positions.
    selected = []
    if water_shapes:
        grid_hits = np.zeros(len(samples), bool)
        for shape in water_shapes:
            hit = shapely.contains_xy(shape, *samples.T)
            if not hit.any():
                selected.append(shape.representative_point().coords[0])
            grid_hits |= hit
        selected.extend(samples[grid_hits])
    wet = np.unique(np.asarray(selected, dtype=float).reshape(-1, 2), axis=0)
    water = Counter(
        mapped_positions=len(wet),
        mapped_pieces=len(water_shapes),
        exported_water_hits=0,
        at_or_above_ground=0,
    )
    if len(wet):
        xy = wet - origin[[0, 2]]
        top = surface_heights(surfaces.get("water"), xy)
        ground = surface_heights(surfaces.get("ground"), xy)
        water.update(
            exported_water_hits=int(np.isfinite(top).sum()),
            at_or_above_ground=int((top >= ground - BURIAL_TOLERANCE_M).sum()),
        )
    trees = Counter(
        mapped_tree_centers=len(tree_centers), mapped_centers_with_foliage=0
    )
    if tree_centers:
        heights = surface_heights(
            surfaces.get("foliage"), np.asarray(tree_centers) - origin[[0, 2]]
        )
        trees["mapped_centers_with_foliage"] = int(np.isfinite(heights).sum())
    return dict(water), dict(trees)


def _routes(groups, surfaces, origin, tile):
    counts = Counter()
    by_kind = defaultdict(Counter)
    candidates = []
    center = np.asarray(tile.polygon.centroid.coords[0])
    findings = []
    for material, records in groups.items():
        xy = np.array([[x, z] for _, x, z in records]) - origin[[0, 2]]
        heights = surface_heights(surfaces.get(material), xy) + origin[1]
        ground = surface_heights(surfaces.get("ground"), xy) + origin[1]
        for (way, x, z), base, top in zip(records, ground, heights):
            status = classify(base, top)
            counts[status] += 1
            by_kind[way.kind][status] += 1
            if status == "material_present_at_or_above_terrain":
                is_walk = way.tags.get("highway") in ("footway", "pedestrian", "path")
                candidates.append(
                    (
                        not is_walk,
                        np.hypot(x - center[0], z - center[1]),
                        way.id,
                        x,
                        z,
                        top,
                        way,
                    )
                )
            elif len(findings) < 5:
                findings.append(
                    {
                        "way": way.id,
                        "status": status,
                        "east_south_m": [round(x, 3), round(z, 3)],
                    }
                )
    view = None
    if candidates:
        _, _, wid, x, z, top, way = min(candidates, key=lambda r: r[:5])
        pos = shapely.Point(x, z)
        lines = [
            p for p in shapely.get_parts(way.centerline) if p.geom_type == "LineString"
        ]
        path = min(lines, key=lambda l: l.distance(pos))
        station = path.project(pos)
        fwd = station + 8 if path.length - station >= station else station - 8
        target = np.asarray(path.interpolate(np.clip(fwd, 0, path.length)).coords[0])
        view = {
            "basis": "mapped route and exported surface",
            "way": wid,
            "eye_east_up_south_m": [x, top + EYE_M, z],
            "look_at_east_up_south_m": [target[0], top + EYE_M - 0.30, target[1]],
        }
    return {
        "samples": sum(counts.values()),
        "by_status": dict(counts),
        "by_kind": dict(by_kind),
        "example_findings": findings,
    }, view


def _fraction(p, q):
    return float(p / q) if q else None


def _summarize(terrain, vegetation, residual):
    terrain.update(
        independent_ground=_residuals(residual["independent_ground"]),
        input_ground_consistency=_residuals(residual["input_ground"]),
    )
    vegetation.update(
        tall_green_proxy_coverage=_fraction(
            vegetation["matched_crown_samples"],
            vegetation["tall_green_reference_samples"],
        ),
        matched_crown_height=_residuals(residual["matched_crown"]),
    )


def grade_environment(build_dir, cache_dir=Path(".cache"), *, assembly=None):
    """Return per-tile measurements on the specified final GLB in the build's frame."""
    build, cache = Path(build_dir), Path(cache_dir)
    manifest = json.loads((build / "manifest.json").read_text())
    sources = json.loads((build / "sources.json").read_text())
    path = Path(assembly) if assembly is not None else build / manifest["assembly"]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if assembly is None and digest != manifest["assembly_sha256"]:
            raise ValueError("Assembly differs from its manifest")
        f.seek(0)
        scene = trimesh.load(f, file_type="glb", force="scene", process=False)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"], float)
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    entries = {t["id"]: t for t in manifest["tiles"]}
    if len(entries) != len(manifest["tiles"]) or set(entries) != {
        t.key for t in grid.tiles()
    }:
        raise ValueError("Missing or duplicate tile manifest entries")
    survey = prepare_survey(
        grid,
        cache / "worldblox",
        source="global" if "snapshot_sha256" in sources["survey"] else "alameda",
    )
    signatures = _source_ids(sources["survey"])
    if signatures != _source_ids(survey.provenance):
        raise ValueError("Reference sources differ from the pinned build")
    responses = sources["map"]["responses_sha256"]
    scenery = pinned_scenery(grid, cache, responses)
    tiles = {}
    totals = {k: Counter() for k in ("terrain", "vegetation", "water", "routes")}
    all_residuals = defaultdict(list)
    kinds = defaultdict(Counter)
    cover_counts, cover_errors = defaultdict(Counter), defaultdict(list)
    cover_extent = Counter()
    for tile in grid.tiles():
        if not np.allclose(
            entries[tile.key]["bounds_east_south_m"], tile.bounds, rtol=0, atol=1e-6
        ):
            raise ValueError(f"Tile {tile.key} bounds disagree with the grid")
        samples = _lattice(tile.bounds)
        groups = samples_by_material(scenery, tile, grid)
        surfaces = surface_meshes(scene, tile.key, set(groups) | {"foliage", "water"})
        terrain, vegetation, residual, ground = _terrain_vegetation(
            samples, surfaces.get("ground"), surfaces.get("foliage"), survey, origin
        )
        water, trees = _water_and_trees(scenery, tile, grid, samples, surfaces, origin)
        vegetation.update(trees)
        cc, ce, extent = grade_groundcover(
            scenery, tile, samples, scene, surfaces.get("ground"), origin, survey
        )
        cover_extent.update(extent)
        for kind, values in cc.items():
            cover_counts[kind].update(values)
            cover_errors[kind].extend(ce.get(kind, []))
        routes, view = _routes(groups, surfaces, origin, tile)
        if view is None and np.isfinite(ground).any():
            center = np.asarray(tile.polygon.centroid.coords[0])
            ix = np.flatnonzero(np.isfinite(ground))
            i = ix[np.linalg.norm(samples[ix] - center, axis=1).argmin()]
            x, z = samples[i]
            view = {
                "basis": "exported ground; no verified route sample",
                "eye_east_up_south_m": [x, ground[i] + EYE_M, z],
                "look_at_east_up_south_m": [x + 1, ground[i] + EYE_M - 0.30, z - 6],
            }
        for key, part in (
            ("terrain", terrain),
            ("vegetation", vegetation),
            ("water", water),
            ("routes", routes["by_status"]),
        ):
            totals[key].update(part)
        for k, v in residual.items():
            all_residuals[k].append(v)
        for kind, count in routes["by_kind"].items():
            kinds[kind].update(count)
        _summarize(terrain, vegetation, residual)
        tiles[tile.key] = {
            "terrain": terrain,
            "routes": routes,
            "vegetation": vegetation,
            "groundcover": summarize_groundcover(cc, ce, extent),
            "water": water,
            "walking_view": view,
        }
    total = {k: dict(v) for k, v in totals.items()}
    _summarize(
        total["terrain"],
        total["vegetation"],
        {k: np.concatenate(v) for k, v in all_residuals.items()},
    )
    total["groundcover"] = summarize_groundcover(
        cover_counts, cover_errors, cover_extent
    )
    total["routes"] = {
        "samples": sum(total["routes"].values()),
        "by_status": total["routes"],
        "by_kind": dict(kinds),
    }
    return {
        "assembly": str(path),
        "assembly_sha256": digest,
        "base_assembly_sha256": manifest["assembly_sha256"],
        "bounds_wsen": list(grid.bounds),
        "survey_snapshot_ids": signatures,
        "osm_responses_sha256": responses,
        "grid_lattice_spacing_m": SAMPLE_M,
        "route_max_sample_spacing_m": SPACING_M,
        "eye_height_m": EYE_M,
        "scope": {
            "terrain": "Vertical intersections with transformed final assembly triangles against independent ground returns averaged by one-meter cell at lattice positions. No datum adjustment. Input-ground consistency includes filled or coarse modeled ground.",
            "routes": "Input consistency at mapped clipped centerlines. Expected material can also be supplied by overlapping objects. Does not determine real path width, edge location or accessibility.",
            "vegetation": "Proxy uses NAIP NDVI >= 0.35 and independent earlier-flight surface >= 2 m above modeled ground. Crown heights compare only common qualified hits. Time changes, green roofs and shadows affect interpretation. Mapped tree positions check input consistency.",
            "groundcover": "Mapped lawns, meadows, pitches and other grass-material polygons. Whole-tile lattice also checks exported grass-material extent against all mapped grass-material geometries. Samples test highest matching material and terrain, with one interior point for small regions. Overlapping uses may count a location in multiple categories. RGB error compares a nearest embedded base-color texel at the actual hit UV to primary aerial RGB. It does not independently verify ground cover, species, grass blades, shadows, other occluders or appearance in the game.",
            "water": "Mapped polygons and waterways against water-material triangles. The narrow-feature fallback samples an interior point. Real water levels and seasonality need independent observations.",
            "walking_view": "Proposed inspection viewpoint 1.65 m above exported surfaces. This is an inspection coordinate, not photometric or visual validation.",
        },
        "tiles": tiles,
        "totals": total,
    }
