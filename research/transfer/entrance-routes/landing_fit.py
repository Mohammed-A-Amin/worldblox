"""Estimate a bounded crossfall from the two approaches to a mapped stair flight."""
import numpy as np
import shapely


def approach_planes(feature, survey, limit):
    line = feature.centerline
    half_width = feature.geometry.area / (2 * line.length)
    fit_width = max(.15, .8 * half_width)
    planes = []
    for start in (True, False):
        tip = np.asarray(line.coords[0 if start else -1])
        at = min(.25, line.length/2)
        inner = np.asarray(line.interpolate(at if start else line.length-at).coords[0])
        tangent = tip - inner
        tangent /= max(np.linalg.norm(tangent), 1e-9)
        normal = tangent[::-1] * [-1,1]
        center = tip + .25 * tangent
        probes = np.stack((center-fit_width*normal, center+fit_width*normal))
        left, right = survey.terrain_height(probes)
        slope = np.clip((right-left)/(2*fit_width), -limit, limit)
        planes.append(slope * normal)
    return np.asarray(planes)


def slopes(line, centers, planes):
    stations = shapely.line_locate_point(line,shapely.points(centers))
    end_distances = np.column_stack((stations, line.length-stations))
    weights = np.clip(1-end_distances/1.5,0,1)
    return (weights @ planes) / np.maximum(1,weights.sum(axis=1,keepdims=True))
