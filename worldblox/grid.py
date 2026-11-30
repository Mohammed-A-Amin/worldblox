"""Metric east/south grid with a single fixed origin for a geographic selection."""

from dataclasses import dataclass
from math import ceil, cos, radians, sqrt

import numpy as np
from pyproj import Geod
from shapely.geometry import box

BERKELEY = (-122.2670, 37.8681, -122.2492, 37.8754)
TILE_METERS = 143.36
METERS_PER_STUD = 0.28


@dataclass(frozen=True)
class Tile:
    col: int
    row: int
    bounds: tuple

    @property
    def key(self):
        return f"r{self.row:02d}_c{self.col:02d}"

    @property
    def polygon(self):
        return box(*self.bounds)


class Grid:
    """Local equirectangular frame using WGS84 radii, adequate for small regional builds.

    Longitude wraps across the date line. Latitude is positive north in the source
    and local Z increases south. Interpolating the geodesic meridian span pins
    the four geographic bounds exactly to the matching edges of the output.
    """

    def __init__(self, bounds=BERKELEY, tile_size=TILE_METERS):
        self.bounds = tuple(float(n) for n in bounds)
        w, s, e, n = self.bounds
        span = (e - w) % 360
        if not (0 < span < 180 and -90 <= s < n <= 90 and tile_size > 0):
            raise ValueError(
                "Provide ordered regional WGS84 bounds and a positive tile size"
            )
        self.tile_size = tile_size
        lat = radians((s + n) / 2)
        f = 1 / 298.257223563
        self._dx = (
            radians(1)
            * 6378137
            * cos(lat)
            / sqrt(1 - f * (2 - f) * (1 - cos(lat) ** 2))
        )
        self.height = Geod(ellps="WGS84").inv(w, s, w, n)[2]
        self.width = span * self._dx
        self._dz = self.height / (n - s)
        self.cols, self.rows = (
            ceil(self.width / tile_size),
            ceil(self.height / tile_size),
        )

    def project(self, lon, lat):
        west, _, _, north = self.bounds
        return ((np.asarray(lon) - west + 180) % 360 - 180) * self._dx, (
            north - np.asarray(lat)
        ) * self._dz

    def lonlat(self, x, z):
        west, _, _, north = self.bounds
        return (west + np.asarray(x) / self._dx + 180) % 360 - 180, north - np.asarray(
            z
        ) / self._dz

    def tiles(self):
        for row in range(self.rows):
            for col in range(self.cols):
                x, z = col * self.tile_size, row * self.tile_size
                yield Tile(
                    col,
                    row,
                    (
                        x,
                        z,
                        min(self.width, x + self.tile_size),
                        min(self.height, z + self.tile_size),
                    ),
                )

    @property
    def polygon(self):
        return box(0, 0, self.width, self.height)
