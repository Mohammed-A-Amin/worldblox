"""Grow measured crowns across pedestrian paths while keeping the trunks outside."""

from collections import Counter

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import Point, STRtree

from worldblox.canopy import MAX_RADIUS, MIN_RADIUS, _exclusions, _tile_crowns
from worldblox.mapdata import Scenery
from worldblox.terrain_fit import raster_centers


def is_path(feature):
    return feature.kind == "road" and feature.tags.get("highway") in {
        "footway",
        "path",
        "pedestrian",
    }


def distances(index, points):
    result = np.full(len(points), np.inf)
    if len(index):
        pair, dist = index.query_nearest(
            points, all_matches=False, return_distance=True
        )
        result[pair[0]] = dist
    return result


def path_sites(index, x, z, radius):
    center = Point(x, z)
    neighbors = index.query(center, predicate="dwithin", distance=radius)
    if not len(neighbors):
        return np.empty((0, 2))
    extent = (x - radius, z - radius, x + radius + 1e-8, z + radius + 1e-8)
    xy = raster_centers(extent, 1.0, (0.5, 0.5))
    xy = xy[np.linalg.norm(xy - (x, z), axis=1) <= radius]
    path = shapely.union_all(index.geometries[neighbors])
    return xy[shapely.intersects_xy(path, *xy.T)]


def crown_support(survey, peak, sites):
    if len(sites) < 3:
        return "sparse_path"
    x, z = sites.T
    ground = survey.ground(x, z)
    base = survey.ground(peak.x, peak.z)
    if not np.isfinite(ground).all() or base + 0.30 * peak.top < max(ground) + 2.75:
        return "walking_clearance"
    height = survey.surface(x, z) - ground
    red = survey.color(x, z)[:, 0].astype(float)
    nir = survey.nir(x, z).astype(float)
    tall_green = (height >= 3.0) & (nir + red > 0) & (nir - red >= 0.30 * (nir + red))
    if tall_green.sum() < 3 or tall_green.mean() < 0.5:
        return "sparse_vegetation"
    return "supported"


def propose(grid, survey, buildings, scenery, original, guarded):
    """Return all old radii, with additions/expansions in stable priority order."""
    peaks = [p for tile in grid.tiles() for p in _tile_crowns(tile, survey)]
    if not peaks:
        return {}, {}
    xy = np.array([(p.x, p.z) for p in peaks])
    points = shapely.points(xy)
    paths = STRtree([f.geometry for f in scenery.features if is_path(f)])
    remaining = [f for f in scenery.features if not is_path(f)]
    blockers = _exclusions(buildings, Scenery(remaining, scenery.index, scenery.bounds))
    hard = distances(blockers, points)
    path_distance = distances(paths, points)
    radii = dict(original)
    neighbors = cKDTree(xy)
    counts = Counter()
    for i in sorted(
        range(len(peaks)),
        key=lambda j: (
            -peaks[j].radius,
            -peaks[j].support,
            -peaks[j].top,
            peaks[j].z,
            peaks[j].x,
        ),
    ):
        peak = peaks[i]
        key = (peak.x, peak.z)
        radius = min(peak.radius, hard[i] - 0.05)
        if radius <= path_distance[i] - 0.05:
            continue
        for j in neighbors.query_ball_point(xy[i], 2 * MAX_RADIUS):
            if j == i:
                continue
            other = tuple(xy[j])
            if other in radii:
                radius = min(radius, np.linalg.norm(xy[j] - xy[i]) - radii[other])
        radius = np.floor(2 * radius * 1000) / 2000
        if (
            radius < MIN_RADIUS
            or radius <= radii.get(key, 0)
            or radius < path_distance[i]
        ):
            continue
        if path_distance[i] < max(0.11, 0.09 * radius) + 0.05:
            counts["trunk_setback"] += 1
            continue
        if guarded:
            reason = crown_support(survey, peak, path_sites(paths, *key, radius))
            if reason != "supported":
                counts[reason] += 1
                continue
        counts["expanded" if key in radii else "added"] += 1
        radii[key] = radius
    return radii, dict(counts)
