"""Infer additional tree crowns from coincident above-ground returns and vegetation."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage
from shapely import Point, STRtree

from .mapdata import Feature, Scenery
from .terrain_fit import raster_centers

# All distances are horizontal meters on the shared one-meter survey lattice.
NDVI = 0.30
MIN_HEIGHT = 3.0
MAX_HEIGHT = 45.0
MIN_RADIUS = 1.25
MAX_RADIUS = 5.0
HALO = 16


@dataclass(frozen=True)
class Crown:
    x: float
    z: float
    top: float
    radius: float
    support: float


def _tile_crowns(tile, survey):
    lo_x, lo_z, hi_x, hi_z = tile.bounds
    x, z = np.meshgrid(
        np.arange(np.floor(lo_x) - HALO, np.ceil(hi_x) + HALO) + 0.5,
        np.arange(np.floor(lo_z) - HALO, np.ceil(hi_z) + HALO) + 0.5,
    )
    h = survey.surface(x, z) - survey.ground(x, z)
    red = survey.color(x, z)[..., 0].astype(float)
    nir = np.asarray(survey.nir(x, z), dtype=float)
    green = (nir - red) >= NDVI * (nir + red)
    observed = (nir + red > 0) & green & (h >= MIN_HEIGHT) & (h <= MAX_HEIGHT)
    if not observed.any():
        return
    # Fill isolated missing returns only in locally supported foliage. A disk
    # inscribed in this mask supplies a conservative horizontal crown radius.
    density = ndimage.uniform_filter(observed.astype(float), size=5, mode="constant")
    interior = ndimage.distance_transform_edt(density >= 0.44 - 1e-8)
    # Cap support width before local-max selection so each tile's halo suffices.
    radius = np.minimum(interior, MAX_RADIUS)
    # Highest measured surface wins among the interior of similarly wide patches.
    jitter = ((x.astype(int) * 31 + z.astype(int) * 331) % 997) * 1e-8
    score = np.where(observed, radius + np.clip(h, 0, MAX_HEIGHT) / 100 + jitter, 0)
    peaks = (score == ndimage.maximum_filter(score, size=9)) & observed
    owned = (lo_x <= x) & (x < hi_x) & (lo_z <= z) & (z < hi_z)
    for row, col in zip(*np.nonzero(peaks & owned & (radius >= MIN_RADIUS))):
        yield Crown(
            x[row, col], z[row, col], h[row, col], radius[row, col], density[row, col]
        )


def _pedestrian_path(feature):
    return feature.kind == "road" and feature.tags.get("highway") in {
        "footway",
        "path",
        "pedestrian",
    }


def _exclusions(buildings, scenery, *, allow_overhang=False):
    shapes = [polygon.buffer(0.75) for _, polygon, _ in buildings]
    for f in scenery.features:
        if f.kind in {"grove", "tree"}:
            # The existing renderer caps both mapped and grove crowns at 7.5 m.
            shapes.append(f.geometry.buffer(7.5))
        elif allow_overhang and _pedestrian_path(f):
            continue
        elif f.kind in {"road", "bridge", "steps", "wall"} or f.material == "water":
            shapes.append(f.geometry)
    return STRtree(shapes)


def _distances(index, points):
    distance = np.full(len(points), np.inf)
    if len(index):
        pair, values = index.query_nearest(
            points, all_matches=False, return_distance=True
        )
        distance[pair[0]] = values
    return distance


def _overhang_evidence(survey, paths, peak, radius):
    center = Point(peak.x, peak.z)
    nearby = paths.query(center, predicate="dwithin", distance=radius)
    region = shapely.union_all(paths.geometries[nearby])
    x, z = peak.x, peak.z
    xy = raster_centers(
        (x - radius, z - radius, x + radius + 1e-8, z + radius + 1e-8), 1.0, (0.5, 0.5)
    )
    xy = xy[
        (np.linalg.norm(xy - (x, z), axis=1) <= radius)
        & shapely.intersects_xy(region, *xy.T)
    ]
    if len(xy) < 3:
        return "sparse_path"
    ground = survey.ground(*xy.T)
    # The crown mesh starts at 30% of tree height. Include paving above grade.
    lowest = survey.ground(x, z) + 0.30 * peak.top
    if (
        not np.isfinite(ground).all()
        or not np.isfinite(lowest)
        or lowest < max(ground) + 2.75
    ):
        return "walking_clearance"
    height = survey.surface(*xy.T) - ground
    red = survey.color(*xy.T)[:, 0].astype(float)
    nir = survey.nir(*xy.T).astype(float)
    observed = (
        (height >= MIN_HEIGHT) & (nir + red > 0) & (nir - red >= NDVI * (nir + red))
    )
    if observed.sum() < 3 or observed.mean() < 0.5:
        return "sparse_vegetation"
    return None


def _grow_over_paths(survey, buildings, scenery, peaks, points, index, order, placed):
    paths = STRtree([f.geometry for f in scenery.features if _pedestrian_path(f)])
    decisions = Counter()
    if not len(paths):
        return decisions
    hard = _distances(_exclusions(buildings, scenery, allow_overhang=True), points)
    path_distance = _distances(paths, points)
    # Existing crowns have priority, including those visited later in this pass.
    for i in order:
        peak = peaks[i]
        radius = min(peak.radius, hard[i] - 0.05)
        if radius <= path_distance[i] - 0.05:
            continue
        neighbors = index.query(points[i], predicate="dwithin", distance=2 * MAX_RADIUS)
        available = min(
            (
                points[i].distance(points[j]) - placed[j]
                for j in neighbors
                if j != i and j in placed
            ),
            default=radius,
        )
        radius = np.floor(2000 * min(radius, available)) / 2000
        if (
            radius < MIN_RADIUS
            or radius <= placed.get(i, 0)
            or radius < path_distance[i]
        ):
            continue
        # Match the trunk radius used by the physical tree mesh.
        if path_distance[i] < max(0.11, 0.09 * radius) + 0.05:
            decisions["trunk_setback"] += 1
            continue
        reason = _overhang_evidence(survey, paths, peak, radius)
        if reason:
            decisions[reason] += 1
            continue
        decisions["expanded" if i in placed else "added"] += 1
        placed[i] = radius
    return decisions


def infer_survey_canopy(grid, survey, buildings, scenery, *, over_paths=False):
    """Return an augmented scenery index and evidence for accepted crowns.

    This only reads generation-time inputs. A region without NIR cannot support
    the optical/height conjunction and retains its supplied mapped vegetation.
    """
    report = {
        "ndvi_threshold": NDVI,
        "height_range_m": [MIN_HEIGHT, MAX_HEIGHT],
        "eligible_peaks": 0,
        "excluded_by_map_or_existing_crown": 0,
        "excluded_by_another_candidate": 0,
        "accepted": [],
    }
    if survey.nir(np.array([0.5]), np.array([0.5])) is None:
        return scenery, {**report, "status": "no_near_infrared_band"}
    candidates = [p for tile in grid.tiles() for p in _tile_crowns(tile, survey)]
    report["eligible_peaks"] = len(candidates)
    if not candidates:
        return scenery, {**report, "status": "no_supported_peaks"}
    pts = shapely.points([(p.x, p.z) for p in candidates])
    clearance = _distances(_exclusions(buildings, scenery), pts)
    candidates_index = STRtree(pts)
    # Larger, better supported crowns have precedence; deterministic across tile boundaries.
    order = sorted(
        range(len(pts)),
        key=lambda i: (
            -candidates[i].radius,
            -candidates[i].support,
            -candidates[i].top,
            candidates[i].z,
            candidates[i].x,
        ),
    )
    placed = {}
    extra = []
    envelopes = []
    for i in order:
        p = candidates[i]
        radius = min(p.radius, clearance[i] - 0.05)
        if radius < MIN_RADIUS:
            report["excluded_by_map_or_existing_crown"] += 1
            continue
        point = pts[i]
        nearby = candidates_index.query(
            point, predicate="dwithin", distance=radius + MAX_RADIUS
        )
        remaining = min(
            (point.distance(pts[j]) - placed[j] for j in nearby if j in placed),
            default=radius,
        )
        radius = min(radius, remaining)
        if radius < MIN_RADIUS:
            report["excluded_by_another_candidate"] += 1
            continue
        placed[i] = radius
    # Snap once after all baseline conflicts are resolved. Reapplying floor when
    # serializing a half-millimetre radius can remove a second step in binary float.
    placed = {i: np.floor(2000 * r) / 2000 for i, r in placed.items()}
    if over_paths:
        report["pedestrian_path_adjustments"] = dict(
            _grow_over_paths(
                survey,
                buildings,
                scenery,
                candidates,
                pts,
                candidates_index,
                order,
                placed,
            )
        )
    for i, radius in placed.items():
        p = candidates[i]
        point = pts[i]
        ident = f"survey-crown:{p.x}:{p.z}"
        diameter = round(2 * radius, 3)
        extra.append(
            Feature(
                ident,
                "tree",
                "",
                Point(p.x, p.z),
                {"height": str(round(p.top, 3)), "diameter_crown": str(diameter)},
            )
        )
        envelopes.append(point.buffer(radius).envelope)
        report["accepted"].append(
            {
                "id": ident,
                "east_south_m": [p.x, p.z],
                "height_m": round(p.top, 3),
                "radius_m": diameter / 2,
                "local_support_fraction": round(p.support, 3),
            }
        )
    index = STRtree([*scenery.index.geometries, *envelopes])
    return Scenery(
        scenery.features + extra, index, scenery.bounds, scenery.entrances, scenery.passage_links
    ), {**report, "status": "evaluated"}
