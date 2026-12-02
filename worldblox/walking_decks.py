"""Estimate exposed upper walking decks from mapped paths and native surface samples."""
from collections import defaultdict

import numpy as np
import shapely

from .buildings import _colors_at
from scipy.spatial import cKDTree


def deck_paths(buildings, scenery):
    index = shapely.STRtree([p for _, p, _ in buildings])
    result = defaultdict(list)
    for path in scenery.features:
        tags = path.tags
        if (path.centerline is None or tags.get("highway") not in {"footway", "path", "pedestrian"}
                or tags.get("indoor", "no") != "no" or tags.get("covered", "no") != "no"
                or tags.get("bridge", "no") != "no" or tags.get("tunnel", "no") != "no"):
            continue
        try:
            level = float(tags.get("level", ""))
            layer = float(tags.get("layer", "0"))
        except ValueError:
            continue
        if not np.isfinite(level) or level <= 0:
            continue
        if "indoor" not in tags and not (np.isfinite(layer) and layer > 0):
            continue
        for i in index.query(path.centerline, predicate="intersects"):
            fid, poly, _ = buildings[i]
            inside = path.centerline.intersection(poly.buffer(-.10))
            if inside.length >= 2:
                result[fid].append((path.id, inside, level))
    return result


def fit_deck(mesh, footprint, paths, survey):
    info = {"paths": sorted({way for way, _, _ in paths})}
    def reject(reason):
        return mesh, {**info, "status": reason}
    observe = getattr(survey, "surface_observations", None)
    if not callable(observe):
        return reject("no direct surface measurements")
    if len({level for _, _, level in paths}) != 1:
        return reject("conflicting mapped levels")
    xy, heights = observe(footprint.bounds)
    owned = shapely.contains_xy(footprint.buffer(-.15), *xy.T)
    ok = owned & np.isfinite(heights)
    if ok.sum() < 12 or ok.sum() < .70 * owned.sum():
        return reject("sparse deck observations")
    xy, heights = xy[ok], heights[ok]
    corridor = shapely.union_all([line for _, line, _ in paths]).buffer(1.1)
    nearby = heights[shapely.contains_xy(corridor, *xy.T)]
    if len(nearby) < 5:
        return reject("sparse path observations")
    # Select a measured elevation band by votes. Sorting makes the sliding
    # window independent of an arbitrary elevation-bin origin.
    ordered = np.sort(nearby)
    ends = np.searchsorted(ordered, ordered + .40)
    counts = ends - np.arange(len(ordered))
    start = int(counts.argmax())
    if counts[start] < .4 * len(nearby):
        return reject("no dominant walking level")
    height = np.median(ordered[start:ends[start]])
    mask = abs(heights-height) < .35
    if mask.sum() < 10 or mask.mean() < .4:
        return reject("no dominant deck surface")
    center = xy[mask].mean(axis=0)
    design = np.column_stack((xy-center, np.ones(len(xy))))
    plane, _, rank, _ = np.linalg.lstsq(design[mask], heights[mask], rcond=None)
    if rank < 3 or np.linalg.norm(plane[:2]) > .08:
        return reject("unresolved deck slope")
    # A second broad, level surface can be a real higher wing. Preserve it
    # until the footprint can be split using evidence for both roof levels.
    higher = heights - design @ plane > 1.
    tree = cKDTree(xy)
    for at in xy[higher]:
        neighbors = tree.query_ball_point(at, 2.5)
        raised = heights[neighbors][higher[neighbors]]
        if len(raised) >= 8 and len(raised) >= .8 * len(neighbors) and np.ptp(raised) <= .30:
            return reject("coherent upper surface")
    distance = cKDTree(xy[mask]).query(xy)[0]
    coverage = np.mean(distance <= 3.)
    if coverage < .75:
        return reject("deck measurements too localized")
    top_count = len(mesh.vertices)//2
    top, floor = mesh.vertices[:top_count], mesh.vertices[top_count:]
    if len(top)!=len(floor) or not np.array_equal(top[:,[0,2]],floor[:,[0,2]]):
        return reject("unsupported shell topology")
    predicted = (top[:,[0,2]]-center)@plane[:2]+plane[2]
    if np.min(predicted-floor[:,1]) < .30:
        return reject("deck conflicts with shell floor")
    # Keep elevated detail that the original mesh explains better away from
    # the walking surface. Lock every triangle intersecting the path to the
    # plane so paving cannot clip through a tall vertex at an outside corner.
    roof_faces = mesh.faces[np.all(mesh.faces < top_count, axis=1)]
    plan_faces = shapely.polygons(top[roof_faces][:,:,[0,2]])
    protected = np.unique(roof_faces[shapely.intersects(plan_faces, corridor.buffer(1.))])
    keep = np.zeros(top_count, dtype=bool)
    _, vegetation = _colors_at(survey, xy)
    for i, local in enumerate(tree.query_ball_point(top[:,[0,2]], 2.5)):
        if len(local) < 5 or top[i,1] < predicted[i]+.40:
            continue
        local = np.asarray(local)
        reliable = local[(vegetation[local]<.28) & (heights[local]>predicted[i]+.35)]
        if len(reliable) < max(5, .6*len(local)):
            continue
        local_plane, _, local_rank, _ = np.linalg.lstsq(design[reliable], heights[reliable], rcond=None)
        residual = abs(heights[reliable] - design[reliable] @ local_plane)
        if local_rank < 3 or np.quantile(residual,.75) > .25:
            continue
        native = heights[local]
        keep[i] = (np.median(abs(native-top[i,1])) + .35 <
                   np.median(abs(native-predicted[i])))
    keep[protected] = False
    candidate = mesh.copy()
    candidate.vertices[:top_count,1] = np.where(keep, top[:,1], predicted)
    return candidate, {**info, "status":"fitted", "samples":int(mask.sum()),
                       "coverage_within_3m":float(coverage), "retained_upper_vertices":int(keep.sum()), "plane":plane.tolist(),
                       "center":center.tolist(), "mapped_level":paths[0][2]}
