import numpy as np
import shapely
import trimesh
from shapely.ops import substring

from benchmark_native import geometry_columns
from worldblox.mapdata import _stair_count


def separate_treads(groups, packed, origin, feature):
    """Match horizontal native top faces against the exact original tread footprints."""
    payload, _, blobs, _, _ = packed
    scale = payload["metersPerStud"]
    count = _stair_count(feature)
    line = feature.centerline
    width = feature.geometry.area / line.length
    footprints = [substring(line, k * line.length / count, (k + 1) * line.length / count)
                  .buffer(width / 2, cap_style="flat", join_style="round", quad_segs=3)
                  for k in range(count)]
    index = shapely.STRtree(footprints)
    selected, remaining, identities = [], [], []
    for row in groups["overlapping_route"]:
        xyz = (geometry_columns(row, blobs[row["key"]])[0].astype(float) + row["center"]) * scale + origin
        flat = xyz[:, :, [0, 2]]
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        top = np.flatnonzero((normal[:, 1] > 1e-8) & (np.ptp(xyz[:, :, 1], axis=1) < 2e-5))
        pi, ti = index.query(shapely.points(flat[top].mean(axis=1)), predicate="within")
        ids = top[pi]
        polygons = shapely.polygons(flat[ids])
        area = shapely.area(polygons)
        share = shapely.area(shapely.intersection(polygons, index.geometries[ti])) / area
        match = share > .999
        chosen = np.unique(ids[match])
        keep = np.ones(len(xyz), dtype=bool)
        keep[chosen] = False
        identities.extend((row["node"], row["key"], int(i), int(k)) for i, k in zip(ids[match], ti[match]))
        selected.append(xyz[chosen])
        remaining.append(xyz[keep])

    def mesh(parts):
        vertices = np.concatenate(parts).reshape(-1, 3)
        return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)

    return {"stair": mesh(selected), "overlapping_route": mesh(remaining)}, identities
