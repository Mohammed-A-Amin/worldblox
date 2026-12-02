"""Protect fixed-elevation route geometry when fitting a triangulated ground surface."""

from collections import defaultdict

import numpy as np
import shapely


def rigid_route_footprint(scenery, bounds):
    # Benches and lamps have fixed local geometry extending beyond their mapped origin.
    # Two metres contains the existing prop templates, including an oriented bench.
    nearby = scenery.index.query(shapely.box(*bounds).buffer(2), predicate="intersects")
    features = [scenery.features[i] for i in nearby]
    routes = defaultdict(list)
    rigid = []
    for feature in features:
        if feature.kind in ("road", "bridge", "steps"):
            routes[feature.material].append(feature.geometry)
        if feature.kind in ("bridge", "steps"):
            rigid.append(feature.geometry)

    # The walker's top surface may come from a same-material object crossing a draped road.
    for material, pieces in routes.items():
        corridor = shapely.union_all(pieces)
        for feature in features:
            if feature.kind in ("bench", "lamp"):
                if material not in ("wood", "metal", "concrete"):
                    continue
                fixed = feature.geometry.buffer(2)
            elif (
                feature.kind in ("road", "steps", "bridge", "tree", "grove")
                or feature.material != material
                or feature.material == "grass"
                or feature.tags.get("leisure") == "pitch"
            ):
                continue
            else:
                fixed = feature.geometry
            if fixed.intersects(corridor):
                rigid.append(fixed.intersection(corridor))
    return shapely.union_all(rigid)


def supporting_posts(x, z, region):
    """Freeze all three posts of every intersected rendered triangle, including its boundary."""
    pinned = np.zeros(x.shape, dtype=bool)
    if region.is_empty:
        return pinned
    ids = np.arange(x.size).reshape(x.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    faces = np.vstack(
        [
            np.stack(vertices, axis=-1).reshape(-1, 3)
            for vertices in ((a, c, b), (b, c, d))
        ]
    )
    plan = np.column_stack((x.ravel(), z.ravel()))
    triangles = shapely.STRtree(shapely.polygons(plan[faces]))
    hits = triangles.query(region, predicate="intersects")
    pinned.ravel()[faces[hits]] = True
    return pinned
