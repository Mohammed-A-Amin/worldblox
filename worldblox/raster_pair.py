"""Use a source-tracked ground/surface raster pair in a bounding box's local metric frame."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


class RasterPairSurvey:
    def __init__(self, grid, appearance, ground_dir, surface_dir):
        self.grid = grid
        self.appearance = appearance
        self.ground_grid, ground = self._load(ground_dir)
        self.surface_grid, surface = self._load(surface_dir)
        fields = ("spacing_m", "margin_m", "vertical_datum")
        if any(ground[k] != surface[k] for k in fields):
            raise ValueError("Supply aligned ground and surface snapshots in the same vertical datum")
        self.spacing = float(ground["spacing_m"])
        self.margin = float(ground["margin_m"])
        if not np.isfinite(self.spacing) or self.spacing <= 0 or not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("Invalid raster spacing or margin")
        required = np.ceil((np.array([grid.height, grid.width])+self.margin)/self.spacing).astype(int)+1
        if self.ground_grid.shape != self.surface_grid.shape or np.any(required > self.ground_grid.shape):
            raise ValueError("Raster shapes must match and cover the selected bounds")
        if not np.isfinite(self.ground_grid).all():
            raise ValueError("Terrain requires complete finite elevations in the ground snapshot")
        self.ground_was_filled = ground.get("nearest_filled", False)
        self.provenance = dict(ground=ground, surface=surface, vertical_datum=ground["vertical_datum"],
                               appearance=appearance.provenance, reference_role="no independent reference supplied")

    def _load(self, folder):
        folder = Path(folder)
        info = json.loads((folder/"source.json").read_bytes())
        if tuple(info["bounds"]) != self.grid.bounds or not info.get("vertical_datum"):
            raise ValueError("Raster bounds or vertical datum do not match the requested build")
        path = folder/"ground.npy"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Raster checksum mismatch in {folder}")
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2 or values.dtype.kind != 'f':
            raise ValueError("Expected a floating-point raster with elevations in metres")
        return values, info

    def _sample(self, raster, x, z, order):
        x, z = np.broadcast_arrays(x, z)
        coords = [(z.ravel()+self.margin)/self.spacing, (x.ravel()+self.margin)/self.spacing]
        return map_coordinates(raster, coords, order=order, prefilter=False, mode="constant", cval=np.nan).reshape(x.shape)

    def ground(self, x, z):
        return self._sample(self.ground_grid, x, z, 1)

    def observed_ground(self, x, z):
        if self.ground_was_filled:
            return np.full(np.broadcast(x, z).shape, np.nan)
        return self._sample(self.ground_grid, x, z, 0)

    def surface(self, x, z):
        return self._sample(self.surface_grid, x, z, 0)

    def _observations(self, bounds, sampler):
        west, north, east, south = bounds
        def posts(lo, hi):
            start = np.ceil((lo+self.margin)/self.spacing)
            stop = np.floor((hi+self.margin)/self.spacing)
            return np.arange(start,stop+1)*self.spacing-self.margin
        x,z = np.meshgrid(posts(west,east), posts(north,south))
        xy = np.column_stack((x.ravel(),z.ravel()))
        return xy, sampler(*xy.T)

    def surface_observations(self, bounds):
        return self._observations(bounds,self.surface)

    def ground_observations(self, bounds):
        return self._observations(bounds,self.observed_ground)

    def color(self, x, z):
        return self.appearance.color(x,z)

    def nir(self, x, z):
        return self.appearance.nir(x,z)

    def reference_surface(self, x, z):
        return np.full(np.broadcast(x,z).shape,np.nan)

    reference_ground = holdout_surface = reference_surface
