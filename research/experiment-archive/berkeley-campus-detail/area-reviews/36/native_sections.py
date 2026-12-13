"""Check exterior shell depth at registered south frontage stations."""
from probe import EDGES, edge_coordinates, native_meshes

import numpy as np


def depth_at(triangles, station, elevation):
    # Intersect the line along the outward axis with the façade triangles.
    a, b, c = np.moveaxis(triangles, 1, 0)
    u, v = (b - a)[:, :2], (c - a)[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = abs(det) > 1e-9
    a, b, c, u, v, det = (array[valid] for array in (a, b, c, u, v, det))
    delta = np.array([station, elevation]) - a[:, :2]
    beta = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / det
    gamma = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) / det
    inside = (beta >= -1e-7) & (gamma >= -1e-7) & (beta + gamma <= 1 + 1e-7)
    return (a[:, 2] + beta * (b - a)[:, 2] + gamma * (c - a)[:, 2])[inside]


if __name__ == '__main__':
    meshes = native_meshes()
    for name in [n for n in meshes if ('_r94099_' in n or '_r7981332_' in n)
                 and n.endswith('wall-finish')]:
        valley = '_r94099_' in name
        edge = EDGES['r94099-e0019' if valley else 'w1410826203-e0007']
        triangles = edge_coordinates(meshes[name], edge)
        print(name)
        for s in ([30, 36, 40, 45, 49, 53, 55, 58, 62, 67, 72] if valley else [2, 6, 10, 20, 30]):
            results = []
            for y in ([76, 80, 86, 90, 94, 96] if valley else [96, 99, 102, 106, 108]):
                depths = depth_at(triangles, s, y)
                results.append(None if not depths.size else round(float(depths.max()), 3))
            print(s, results)
