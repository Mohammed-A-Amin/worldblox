"""Select real, spatially balanced roof returns while streaming the pinned source nodes."""

import hashlib
import io
import json

import laspy
import numpy as np
import shapely

from worldblox.survey import GEODETIC_RADIUS, PRIMARY, _fingerprint
from worldblox.roof_fit import roof_observation_mask


def roof_returns(cache, grid, survey, footprint):
    survey_cache = cache / "worldblox/survey"
    source = json.loads(
        (
            survey_cache / "derived" / _fingerprint(grid) / PRIMARY / "source.json"
        ).read_bytes()
    )
    raw = survey_cache / "raw" / PRIMARY
    spacing = 0.30
    cols, rows = np.ceil(np.array([grid.width, grid.height]) / spacing).astype(int)
    distances = np.full(cols * rows, np.inf)
    winners = np.empty((cols * rows, 3), dtype="float32")
    used_nodes, accepted = 0, 0
    for relative, digest in sorted(source["raw_sha256"].items()):
        if not relative.endswith(".laz"):
            continue
        data = (raw / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed input {relative}")
        cloud = laspy.read(io.BytesIO(data), laz_backend=laspy.LazBackend.Lazrs)
        used_nodes += 1
        possible = (
            (np.asarray(cloud.classification) == 1)
            & (np.asarray(cloud.return_number) == 1)
            & (np.asarray(cloud.number_of_returns) == 1)
            & ~np.asarray(cloud.withheld, dtype=bool)
        )
        mx, my = np.asarray(cloud.x)[possible], np.asarray(cloud.y)[possible]
        lon = np.degrees(mx / GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(my / GEODETIC_RADIUS)))
        x, z = grid.project(lon, lat)
        inside = shapely.contains_xy(footprint, x, z)
        x, z, y = x[inside], z[inside], np.asarray(cloud.z)[possible][inside]
        if not len(x):
            continue
        screen = roof_observation_mask(survey, np.column_stack((x,z)))
        if screen is None:
            raise ValueError("Decimation requires a surface-observation screen")
        keep = (y > survey.ground(x, z) + 2.5) & screen
        x, z, y = x[keep], z[keep], y[keep]
        if not len(x):
            continue
        accepted += len(x)
        col, row = (x / spacing).astype(int), (z / spacing).astype(int)
        index = row * cols + col
        ds = (x - (col + 0.5) * spacing) ** 2 + (z - (row + 0.5) * spacing) ** 2
        order = np.lexsort((ds, index))
        first = order[np.r_[True, np.diff(index[order]) != 0]]
        better = first[ds[first] < distances[index[first]]]
        distances[index[better]] = ds[better]
        winners[index[better]] = np.column_stack((x[better], z[better], y[better]))
    occupied = np.isfinite(distances)
    selected = winners[occupied]
    return (
        selected[:, :2],
        selected[:, 2],
        {
            "spacing_m": spacing,
            "laz_nodes": used_nodes,
            "raw_eligible_returns": accepted,
        },
    )
