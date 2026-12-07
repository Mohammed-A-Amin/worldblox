"""Fit facade details against exterior triangles of the generated shell."""

import numpy as np
from shapely import LineString, Polygon, box, get_coordinates, union_all


def wall_surface(triangles, start, end):
    """Project nearby outward-facing wall triangles to distance along the wall and up."""
    delta = end - start
    length = np.linalg.norm(delta)
    along = delta / length
    outward = np.array([along[1], -along[0]])
    horizontal = triangles[:, :, [0, 2]] - start
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normals, axis=1)
    # Footprint simplification can move the facade line slightly off the source wall.
    # Exclude roof triangles, back faces and neighboring parallel walls.
    mask = (
        (np.abs(horizontal @ outward).max(axis=1) <= 0.12)
        & (np.abs(normals[:, 1]) <= 0.25 * area)
        & (normals[:, [0, 2]] @ outward > 0.75 * area)
    )
    projected = np.stack((horizontal[mask] @ along, triangles[mask, :, 1]), axis=2)
    surfaces = [polygon for points in projected if (polygon := Polygon(points)).area > 1e-8]
    if not surfaces:
        return Polygon()
    merged = union_all(surfaces)
    _, bottom, _, top = merged.bounds
    return merged.intersection(box(0, bottom, length, top))


def covers_module(surface, station, elevation, bounds, width_scale):
    """Check the whole module envelope against the wall, in metres."""
    low, high = bounds
    envelope = box(
        station + low[0] * width_scale,
        elevation + low[1],
        station + high[0] * width_scale,
        elevation + high[1],
    )
    return surface.covers(envelope)


def level_eave(surface, start, end):
    """Return the lowest roof edge across a run that can take a level cornice."""
    if surface.is_empty or end <= start:
        return None
    left, bottom, right, top = surface.bounds
    if start < left or end > right:
        return None
    corners = get_coordinates(surface)[:, 0]
    breaks = np.unique(np.r_[start, end, corners[(corners > start) & (corners < end)]])
    # Test both sides of any step and the intervening span. The upper edge of each
    # connected span is piecewise linear between its projected vertices.
    stations = np.unique(np.concatenate([
        breaks,
        breaks[:-1] + np.diff(breaks) * 0.001,
        breaks[1:] - np.diff(breaks) * 0.001,
        (breaks[:-1] + breaks[1:]) * 0.5,
    ]))
    heights = []
    for station in stations:
        section = surface.intersection(LineString([(station, bottom - 1), (station, top + 1)]))
        if section.is_empty:
            return None
        heights.append(section.bounds[3])
    if max(heights) - min(heights) > 0.22:
        return None
    return min(heights)
