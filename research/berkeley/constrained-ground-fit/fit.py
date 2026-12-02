"""Diagnostic masks for the unconstrained, conservative and two alternate terrain fits."""

import numpy as np
import shapely

from worldblox.route_constraints import rigid_route_footprint, supporting_posts


def masks(scenery, tile, shape):
    x, z = np.meshgrid(
        np.linspace(tile.bounds[0], tile.bounds[2], shape[1]),
        np.linspace(tile.bounds[1], tile.bounds[3], shape[0]),
    )
    near = scenery.index.query(tile.polygon, predicate="intersects")
    routes = [
        scenery.features[i]
        for i in near
        if scenery.features[i].kind in ("steps", "bridge", "road")
    ]
    return {
        "rigid": supporting_posts(x, z, rigid_route_footprint(scenery, tile.bounds)),
        "steps_bridges": supporting_posts(
            x,
            z,
            shapely.union_all(
                [r.geometry for r in routes if r.kind in ("steps", "bridge")]
            ),
        ),
        "all_routes": supporting_posts(
            x, z, shapely.union_all([r.geometry for r in routes])
        ),
    }


def candidates(grid, scenery, source):
    result = {kind: {} for kind in ("rigid", "all_routes", "steps_bridges")}
    counts = []
    for tile in grid.tiles():
        posts = np.load(source / "terrain" / (tile.key + ".npy"))
        mask = masks(scenery, tile, posts.shape)
        counts.append(
            {
                "tile": tile.key,
                "interior_posts": posts[1:-1, 1:-1].size,
                **{k: int(m[1:-1, 1:-1].sum()) for k, m in mask.items()},
            }
        )
        for k, m in mask.items():
            result[k][tile.bounds] = m
    return result, counts
