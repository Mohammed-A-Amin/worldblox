"""Carve mapped ground-level pedestrian passages through closed exterior shells."""

import numpy as np
import trimesh
from shapely.geometry import Point

from .export import MAX_TRIANGLES
from .mapdata import _draped


def passage_shell(shell, polygon, survey, scenery):
    cutters, records = [], []
    for index in sorted(scenery.index.query(polygon)):
        route = scenery.features[index]
        if route.id not in scenery.passage_links or route.kind not in {"road", "steps"}:
            continue
        overlap = polygon.intersection(route.centerline)
        if overlap.length < 1 or not shell.is_volume:
            continue
        footprint = route.geometry.buffer(0.10)
        links = []
        for link in scenery.passage_links[route.id]:
            if not polygon.covers(link.centerline):
                continue
            links.append(link.id)
            footprint = footprint.union(link.geometry.buffer(0.10))
            # Flat-capped ways leave a notch on the outside of a turn.
            ends = {link.centerline.coords[0], link.centerline.coords[-1]}
            shared = ends.intersection((route.centerline.coords[0], route.centerline.coords[-1]))
            radius = min(f.geometry.area / (2 * f.centerline.length) for f in (route, link))
            for coord in shared:
                footprint = footprint.union(Point(coord).buffer(radius + 0.10))
        cutter = _draped(footprint, survey, 2.8, thickness=4)
        if cutter is None or not cutter.is_volume:
            continue
        # Keep a layer of structure above the passage, even on sloped ground.
        roof = shell.triangles[shell.face_normals[:, 1] > 1e-6]
        if not len(roof) or roof[:, :, 1].min() < cutter.bounds[1, 1] + 0.20:
            continue
        intersection = trimesh.boolean.intersection([shell, cutter], engine="manifold")
        if intersection.is_empty or intersection.volume < 0.01:
            continue
        cutters.append(cutter)
        records.append(dict(way=route.id, approach_ways=links, covered_length_m=round(overlap.length, 2),
                            estimated_ceiling_above_ground_m=2.8))
    if not cutters:
        return shell, []
    result = trimesh.boolean.difference([shell, *cutters], engine="manifold")
    result = clean_passage_mesh(result)
    if not result.is_volume or len(result.faces) > MAX_TRIANGLES:
        return shell, []
    _, distance, face = shell.nearest.on_surface(result.triangles_center)
    colors = shell.visual.face_colors[face].copy()
    colors[distance > 0.002] = [125, 120, 113, 255]
    result.visual.face_colors = colors
    return result, records


def clean_passage_mesh(mesh):
    """Weld collapsed boolean edges and remove duplicate or zero-area faces."""
    result = mesh.copy()
    result.merge_vertices(merge_tex=True, merge_norm=True)
    result.update_faces(result.nondegenerate_faces(height=1e-7))
    result.update_faces(result.unique_faces())
    result.remove_unreferenced_vertices()
    return result
