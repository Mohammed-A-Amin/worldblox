"""Sample coarse global elevation and land cover for a regional build."""

import hashlib
import http.client
import io
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.windows import Window
from scipy import ndimage

from .survey import USER_AGENT, _atomic_bytes, _fingerprint

SPACING = 8.0
MARGIN = 48.0
TILE_DEGREES = {"cover": 3, "relief": 15, "dem30": 1, "dem90": 1}
# Illustrative RGB ground materials for ESA WorldCover 2021 (v200) classes.
PALETTE = {
    0: (124, 118, 106),
    10: (56, 101, 63),
    20: (114, 135, 83),
    30: (139, 161, 95),
    40: (153, 158, 94),
    50: (159, 151, 144),
    60: (185, 167, 136),
    70: (224, 235, 239),
    80: (69, 123, 154),
    90: (96, 141, 120),
    95: (57, 111, 89),
    100: (136, 142, 122),
}


def _lat(y):
    return f"{'N' if y >= 0 else 'S'}{abs(y):02d}"


def _lon(x):
    return f"{'E' if x >= 0 else 'W'}{abs(x):03d}"


def _tile_url(layer, west, south):
    if layer == "cover":
        return (
            "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
            f"ESA_WorldCover_10m_2021_v200_{_lat(south)}{_lon(west)}_Map.tif"
        )
    if layer == "relief":
        return (
            "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
            f"ETOPO_2022_v1_15s_{_lat(south + 15)}{_lon(west)}_surface.tif"
        )
    label = 10 if layer == "dem30" else 30
    resolution = 30 if layer == "dem30" else 90
    tile = f"Copernicus_DSM_COG_{label}_{_lat(south)}_00_{_lon(west)}_00_DEM"
    return f"https://copernicus-dem-{resolution}m.s3.amazonaws.com/{tile}/{tile}.tif"


def _available(url):
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                return True, response.headers.get("ETag") or response.headers.get(
                    "Last-Modified"
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False, None
            if attempt == 2 or (exc.code < 500 and exc.code != 429):
                raise
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def _window_samples(url, lon, lat, categorical):
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT=35,
        GDAL_HTTP_MAX_RETRY=3,
        GDAL_HTTP_RETRY_DELAY=1,
    ):
        with rasterio.open("/vsicurl/" + url if url.startswith(("http://", "https://")) else url) as src:
            # ETOPO uses the compound WGS84 + EGM2008 height CRS (EPSG:9518).
            wgs84 = CRS(src.crs).to_2d().equals(CRS(4326), ignore_axis_order=True)
            transform = src.transform
            if (
                not wgs84
                or transform.b
                or transform.d
                or transform.a <= 0
                or transform.e >= 0
            ):
                raise ValueError(f"Expected a north-up WGS84 grid at {url}")
            cols, rows = ~transform * (lon, lat)
            cols = np.clip(np.asarray(cols) - 0.5, 0, src.width - 1)
            rows = np.clip(np.asarray(rows) - 0.5, 0, src.height - 1)
            x0, y0 = int(cols.min()), int(rows.min())
            x1 = min(src.width, math.ceil(cols.max()) + 1)
            y1 = min(src.height, math.ceil(rows.max()) + 1)
            values = src.read(1, window=Window(x0, y0, x1 - x0, y1 - y0), masked=True)
    raster = values.astype("float32").filled(np.nan)
    return ndimage.map_coordinates(
        raster,
        [rows - y0, cols - x0],
        order=0 if categorical else 1,
        mode="nearest",
        prefilter=False,
    )


def _sample_layer(layer, lon, lat, wanted, evidence, absent=None, *, resolve_tile=None):
    values = np.full(lon.shape, np.nan, dtype="float32")
    if not np.any(wanted):
        return values
    degree = TILE_DEGREES[layer]
    # Index the last pixel on the Earth when the sampling halo reaches a pole.
    y = np.floor(np.clip(lat[wanted], -90, 90 - 1e-9) / degree).astype(int) * degree
    x = np.floor(lon[wanted] / degree).astype(int) * degree
    points = np.flatnonzero(wanted)
    for west, south in sorted(set(zip(x.tolist(), y.tolist()))):
        ids = points[(x == west) & (y == south)]
        url = _tile_url(layer, west, south)
        if resolve_tile is None:
            exists, version = _available(url)
            location = url
        else:
            exists, version, location = resolve_tile(url)
        evidence.append(
            {"layer": layer, "url": url, "source_version": version, "available": exists}
        )
        if not exists:
            if absent is not None:
                absent.flat[ids] = True
            continue
        result = _window_samples(location, lon.flat[ids], lat.flat[ids], layer == "cover")
        if layer == "cover":
            result[result == 0] = np.nan
        values.flat[ids] = result
    return values


def _counts(values):
    classes, counts = np.unique(values, return_counts=True)
    return {str(k): int(n) for k, n in zip(classes, counts)}


def _fetch_grid(grid, *, resolve_tile=None):
    options = {"resolve_tile": resolve_tile} if resolve_tile is not None else {}
    cols = math.ceil((grid.width + 2 * MARGIN) / SPACING) + 1
    rows = math.ceil((grid.height + 2 * MARGIN) / SPACING) + 1
    x, z = np.meshgrid(
        np.arange(cols) * SPACING - MARGIN, np.arange(rows) * SPACING - MARGIN
    )
    lon, lat = grid.lonlat(x, z)
    mask = np.ones(lon.shape, dtype=bool)
    evidence = []
    absent30 = np.zeros(lon.shape, dtype=bool)
    absent90 = np.zeros(lon.shape, dtype=bool)
    heights = _sample_layer("dem30", lon, lat, mask, evidence, absent30, **options)
    tiers = np.where(np.isfinite(heights), 30, 0).astype(np.uint16)
    missing = ~np.isfinite(heights)
    coarse = _sample_layer("dem90", lon, lat, missing, evidence, absent90, **options)
    fill = missing & np.isfinite(coarse)
    heights[fill], tiers[fill] = coarse[fill], 90

    cover = _sample_layer("cover", lon, lat, mask, evidence, **options)
    missing = ~np.isfinite(heights)
    relief = _sample_layer("relief", lon, lat, missing, evidence, **options)
    fill = missing & np.isfinite(relief)
    heights[fill], tiers[fill] = relief[fill], 450
    # Both Copernicus products omit ocean tiles. A 404 alone cannot identify water:
    # also require NOAA bathymetry below sea level and compatible land cover.
    ocean = (
        fill
        & absent30
        & absent90
        & (relief < -1)
        & (~np.isfinite(cover) | (cover == 80))
    )
    heights[ocean], cover[ocean] = 0, 80
    if not np.isfinite(heights).all():
        raise ValueError(
            "Unresolved elevation coverage after Copernicus and NOAA fallback"
        )
    cover = np.nan_to_num(cover, nan=0).astype(np.uint8)
    return (
        heights,
        cover,
        {
            "sources": evidence,
            "elevation_posts_by_nominal_resolution_m": _counts(tiers),
            "worldcover_class_counts": _counts(cover),
            "ocean_bathymetry_supported_posts": int(ocean.sum()),
            "grid_post_spacing_m": SPACING,
            "halo_m": MARGIN,
            "bounds": list(grid.bounds),
            "vertical_datum": "EGM2008",
            "surface_role": "coarse DSM terrain proxy, no measured individual roofs",
            "color_role": "land-cover palette, no facade or aerial RGB observations",
            "sources_metadata": [
                "https://registry.opendata.aws/copernicus-dem/",
                "https://esa-worldcover.org/en/data-access",
                "https://www.ncei.noaa.gov/products/etopo-global-relief-model",
            ],
            "credits": [
                "Copernicus DEM: DLR e.V. 2010–2014 and Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.",
                "ESA WorldCover project 2021, CC BY 4.0.",
                "NOAA National Centers for Environmental Information, ETOPO 2022, https://doi.org/10.25921/fd45-gt74.",
            ],
        },
    )


class GlobalSurvey:
    def __init__(self, grid, heights, cover, provenance):
        self.grid = grid
        self._heights = heights
        self._cover = cover
        self.provenance = provenance
        self.palette = np.asarray(
            [PALETTE.get(i, PALETTE[0]) for i in range(256)], dtype=np.uint8
        )

    def _sample(self, source, x, z, order):
        x, z = np.broadcast_arrays(x, z)
        coordinates = np.stack(
            ((z.ravel() + MARGIN) / SPACING, (x.ravel() + MARGIN) / SPACING)
        )
        samples = ndimage.map_coordinates(
            source, coordinates, order=order, mode="nearest", prefilter=False
        )
        return samples.reshape(x.shape)

    def ground(self, x, z):
        return self._sample(self._heights, x, z, 1)

    def landcover(self, x, z):
        return self._sample(self._cover, x, z, 0)

    def color(self, x, z):
        return self.palette[self.landcover(x, z)]

    # The terrain exporter identifies this categorical palette as mapped ground.
    terrain_color = color

    def nir(self, x, z):
        return None

    def surface(self, x, z):
        return np.full(np.broadcast(x, z).shape, np.nan)

    observed_ground = reference_ground = reference_surface = holdout_surface = surface


def prepare_global_survey(grid, cache_dir, *, resolve_tile=None):
    """Window public GeoTIFFs at native resolution and checksum the sampled snapshot."""
    folder = Path(cache_dir) / "global-survey-v2" / _fingerprint(grid)
    meta_file = folder / "sources.json"
    data_file = folder / "terrain.npz"
    if not meta_file.exists() or not data_file.exists():
        options = {"resolve_tile": resolve_tile} if resolve_tile is not None else {}
        heights, cover, info = _fetch_grid(grid, **options)
        stream = io.BytesIO()
        np.savez_compressed(stream, ground=heights, landcover=cover)
        payload = stream.getvalue()
        info["snapshot_sha256"] = hashlib.sha256(payload).hexdigest()
        _atomic_bytes(data_file, payload)
        _atomic_bytes(meta_file, json.dumps(info, sort_keys=True, indent=2).encode())
    info = json.loads(meta_file.read_bytes())
    payload = data_file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != info["snapshot_sha256"]:
        raise ValueError(f"Global survey snapshot checksum mismatch in {folder}")
    with np.load(io.BytesIO(payload)) as dataset:
        return GlobalSurvey(grid, dataset["ground"], dataset["landcover"], info)
