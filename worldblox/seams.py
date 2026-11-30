"""Compare the physical cut faces of mapped paths at each tile border."""

from collections import defaultdict

import numpy as np
import shapely

SURFACES = {"asphalt", "pavers", "concrete", "gravel"}


def profiles(scene, tile):
    west, north, east, south = tile["bounds_east_south_m"]
    cuts = defaultdict(list)
    for name in scene.graph.nodes_geometry:
        prefix = tile["id"] + "_"
        if not name.startswith(prefix):
            continue
        material = name[len(prefix) :].rsplit("_", 1)[0]
        if material not in SURFACES:
            continue
        matrix, geom = scene.graph[name]
        if not np.allclose(matrix, np.eye(4)):
            raise ValueError("Local tile scenery must use tile-local coordinates")
        mesh = scene.geometry[geom]
        for side, dim, pos in (
            ("W", 0, 0),
            ("E", 0, east - west),
            ("N", 2, 0),
            ("S", 2, south - north),
        ):
            on_edge = np.abs(mesh.vertices[:, dim] - pos) < 0.00005
            cap = mesh.faces[on_edge[mesh.faces].all(axis=1)]
            if len(cap):
                coord = mesh.vertices[cap][:, :, [2 - dim, 1]]
                cuts[side, material].extend(shapely.polygons(coord))
    return {
        key: shapely.union_all(polys, grid_size=0.001) for key, polys in cuts.items()
    }


def compare(first, forward, second, back):
    """Horizontal tangent and height share tile-local origins along a common face."""
    area = gap = 0.0
    empty = shapely.Polygon()
    for material in SURFACES:
        a = first.get((forward, material), empty)
        b = second.get((back, material), empty)
        gap += a.symmetric_difference(b).area
        area += a.union(b).area
    return area, gap
