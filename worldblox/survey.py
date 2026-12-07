"""Sample USGS laser observations and four-band NAIP photographs in a build's metric frame."""

import hashlib
import http.client
import io
import json
import math
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy import ndimage

S3 = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"
PRIMARY = "CA_AlamedaCo_3_2021"
REFERENCE = "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"
NAIP = "https://gis.wildlife.ca.gov/images/rest/services/Base_Remote_Sensing/NAIP_2022_4Band/ImageServer"
GEODETIC_RADIUS = 6378137.0
HALO = 32
RESOLUTION = 1
USER_AGENT = "Worldblox/0.1 Berkeley exterior reconstruction (github.com/Mohammed-A-Amin/worldblox)"


def _atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _fetch(url, path):
    if path.is_file():
        return path.read_bytes()
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
            _atomic_bytes(path, payload)
            return payload
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _mercator(lon, lat):
    return (
        GEODETIC_RADIUS * np.radians(lon),
        GEODETIC_RADIUS * np.arcsinh(np.tan(np.radians(lat))),
    )


def _mercator_bounds(grid):
    xs = [-HALO, grid.width + HALO, -HALO, grid.width + HALO]
    zs = [-HALO, -HALO, grid.height + HALO, grid.height + HALO]
    lon, lat = grid.lonlat(np.array(xs), np.array(zs))
    x, y = _mercator(lon, lat)
    return (x.min() - 2, y.min() - 2, x.max() + 2, y.max() + 2)


def _intersects(key, bounds, cube):
    level, col, row, _ = (int(v) for v in key.split("-"))
    width = (cube[3] - cube[0]) / (2**level)
    x = cube[0] + col * width
    y = cube[1] + row * width
    return (
        x <= bounds[2]
        and x + width >= bounds[0]
        and y <= bounds[3]
        and y + width >= bounds[1]
    )


def _catalog(grid, dataset, raw):
    url = S3 + dataset + "/"
    sources = {}

    def read_json(relative):
        data = _fetch(url + relative, raw / dataset / relative)
        sources[relative] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    info = read_json("ept.json")
    if info["srs"].get("horizontal") != "3857" or info["dataType"] != "laszip":
        raise ValueError(f"Unsupported point-cloud encoding/CRS for {dataset}")
    bounds = _mercator_bounds(grid)
    nodes = set()
    pending = ["0-0-0-0"]
    while pending:
        hierarchy = read_json(f"ept-hierarchy/{pending.pop()}.json")
        for key, count in hierarchy.items():
            if not _intersects(key, bounds, info["bounds"]):
                continue
            if count == -1:
                pending.append(key)
            elif count > 0:
                nodes.add(key)
    return sorted(nodes), sources


def _shape(grid):
    return (
        math.ceil(grid.height / RESOLUTION) + 2 * HALO,
        math.ceil(grid.width / RESOLUTION) + 2 * HALO,
    )


def _reduce_node(grid, bounding, shape, data):
    cloud = laspy.read(io.BytesIO(data))
    x, y = np.asarray(cloud.x), np.asarray(cloud.y)
    keep = (
        (x >= bounding[0])
        & (x <= bounding[2])
        & (y >= bounding[1])
        & (y <= bounding[3])
        & ~np.asarray(cloud.withheld, dtype=bool)
    )
    if not keep.any():
        return None
    lon = np.degrees(x[keep] / GEODETIC_RADIUS)
    lat = np.degrees(np.arctan(np.sinh(y[keep] / GEODETIC_RADIUS)))
    east, south = grid.project(lon, lat)
    cols = np.floor((east + HALO) / RESOLUTION).astype(np.int32)
    rows = np.floor((south + HALO) / RESOLUTION).astype(np.int32)
    inside = (cols >= 0) & (cols < shape[1]) & (rows >= 0) & (rows < shape[0])
    ids = (rows[inside] * shape[1] + cols[inside]).astype(np.int32)
    values = np.asarray(cloud.z, dtype=np.float32)[keep][inside]
    classes = np.asarray(cloud.classification)[keep][inside]
    first = np.asarray(cloud.return_number)[keep][inside] == 1
    # Rank the highest two first returns after excluding LAS noise and withheld points.
    eligible = first & np.isin(classes, [0, 1, 2, 3, 4, 5, 6, 8, 9, 17])
    ids_s, elevations = ids[eligible], values[eligible]
    order = np.lexsort((-elevations, ids_s))
    ids_s, elevations = ids_s[order], elevations[order]
    ids_s, offsets, lengths = np.unique(ids_s, return_index=True, return_counts=True)
    top = elevations[offsets]
    second = np.full_like(top, -np.inf)
    two = lengths >= 2
    second[two] = elevations[offsets[two] + 1]
    ids_g, vals_g = ids[classes == 2], values[classes == 2]
    unique_g, inverse_g = np.unique(ids_g, return_inverse=True)
    return (
        ids_s,
        top,
        second,
        lengths,
        unique_g,
        np.bincount(inverse_g, weights=vals_g),
        np.bincount(inverse_g),
        len(ids),
        np.bincount(classes, minlength=32),
    )


def _laser_raster(grid, dataset, raw):
    shape = _shape(grid)
    size = math.prod(shape)
    ground_sum = np.zeros(size, dtype=np.float64)
    ground_count = np.zeros(size, dtype=np.uint32)
    surface_count = np.zeros(size, dtype=np.uint32)
    first = np.full(size, -np.inf, dtype=np.float32)
    second = np.full_like(first, -np.inf)
    classes = {}
    bounding = _mercator_bounds(grid)
    nodes, sources = _catalog(grid, dataset, raw)
    print(f"Reading {len(nodes)} {dataset} EPT nodes", flush=True)

    def read(key):
        rel = f"ept-data/{key}.laz"
        b = _fetch(S3 + dataset + "/" + rel, raw / dataset / rel)
        return (
            rel,
            hashlib.sha256(b).hexdigest(),
            _reduce_node(grid, bounding, shape, b),
        )

    count = 0
    # Bounded batches keep completed later nodes from stacking up behind a slow request.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(nodes), 24):
            for path, digest, node in pool.map(read, nodes[start : start + 24]):
                sources[path] = digest
                if node is None:
                    continue
                (
                    ids,
                    high,
                    runner_up,
                    counts,
                    ids_g,
                    sums,
                    counts_g,
                    points,
                    by_class,
                ) = node
                second[ids] = np.maximum.reduce(
                    [second[ids], runner_up, np.minimum(first[ids], high)]
                )
                first[ids] = np.maximum(first[ids], high)
                surface_count[ids] += counts.astype(np.uint32)
                ground_sum[ids_g] += sums
                ground_count[ids_g] += counts_g.astype(np.uint32)
                count += points
                for kind in np.flatnonzero(by_class):
                    classes[str(kind)] = classes.get(str(kind), 0) + int(by_class[kind])
    first[surface_count >= 2] = second[surface_count >= 2]
    first[surface_count == 0] = np.nan
    ground = np.divide(
        ground_sum, ground_count, out=np.full(size, np.nan), where=ground_count > 0
    )
    if not np.isfinite(ground).any():
        raise ValueError(f"No ground survey returns in requested area for {dataset}")
    stats = {
        "dataset": dataset,
        "ept": S3 + dataset + "/ept.json",
        "raw_sha256": sources,
        "nodes": len(nodes),
        "points_with_halo": count,
        "classes_with_halo": classes,
        "horizontal": "EPSG:3857 (reprojected to build frame)",
        "vertical": "NAVD88 metres",
        "ground_estimator": "mean of LAS class 2 within 1 m cells",
        "surface_estimator": "second highest nonnoise first return per 1 m cell; highest if single",
    }
    return ground.astype(np.float32).reshape(shape), first.reshape(shape), stats


def _fingerprint(grid):
    lon, lat = grid.lonlat(np.array([0.0, 100.0]), np.array([0.0, 100.0]))
    config = {
        "bounds": list(grid.bounds),
        "corners": [np.asarray(lon).tolist(), np.asarray(lat).tolist()],
        "size": [grid.width, grid.height],
        "version": 1,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _cached_scan(grid, cache, dataset):
    out = cache / "derived" / _fingerprint(grid) / dataset
    stats_file = out / "source.json"
    if not stats_file.exists() or not (out / "raster.npz").exists():
        ground, surface, stats = _laser_raster(grid, dataset, cache / "raw")
        interior = (slice(HALO, -HALO), slice(HALO, -HALO))
        stats["cells_with_surface_fraction"] = float(
            np.isfinite(surface[interior]).mean()
        )
        stats["cells_with_ground_fraction"] = float(
            np.isfinite(ground[interior]).mean()
        )
        blob = io.BytesIO()
        np.savez_compressed(blob, ground=ground, surface=surface)
        _atomic_bytes(out / "raster.npz", blob.getvalue())
        stats["raster_sha256"] = hashlib.sha256(blob.getvalue()).hexdigest()
        _atomic_bytes(stats_file, json.dumps(stats, sort_keys=True, indent=2).encode())
    stats = json.loads(stats_file.read_bytes())
    raster = (out / "raster.npz").read_bytes()
    if hashlib.sha256(raster).hexdigest() != stats["raster_sha256"]:
        raise ValueError(f"Cached survey checksum mismatch in {out}")
    with np.load(io.BytesIO(raster)) as arrays:
        return arrays["ground"], arrays["surface"], stats


def _endpoint(operation, params):
    return NAIP + "/" + operation + "?" + urllib.parse.urlencode(params)


def _photograph(grid, cache):
    extent = list(map(float, grid.bounds))
    lon, lat = grid.lonlat(
        np.array([-HALO, grid.width + HALO]), np.array([grid.height + HALO, -HALO])
    )
    west, east = lon
    south, north = lat
    folder = cache / "raw" / "naip-2022" / _fingerprint(grid)
    size = (
        math.ceil((grid.width + 2 * HALO) / 0.6),
        math.ceil((grid.height + 2 * HALO) / 0.6),
    )
    # The service can enlarge the returned envelope to pad to the desired aspect ratio.
    # Force an exact envelope and read the actual image transform from the GeoTIFF.
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{size[0]},{size[1]}",
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_NearestNeighbor",
        "adjustAspectRatio": "false",
        "bandIds": "0,1,2,3",
        "renderingRule": '{"rasterFunction":"None"}',
        "f": "image",
    }
    url = _endpoint("exportImage", params)
    geotiff = _fetch(url, folder / "rgba-nir.tif")
    with Image.open(io.BytesIO(geotiff)) as img:
        step = img.tag_v2[33550]
        tie = img.tag_v2[33922]
        bands = np.array(img)
    if bands.shape != (size[1], size[0], 4) or bands.dtype != np.uint8:
        raise ValueError("Expected an exact four-band uint8 NAIP export")
    if any(v != 0 for v in tie[:2]) or min(step[:2]) <= 0:
        raise ValueError("Unsupported NAIP GeoTIFF transform")
    envelope = dict(zip(("xmin", "ymin", "xmax", "ymax"), extent))
    envelope["spatialReference"] = {"wkid": 4326}
    query = _endpoint(
        "query",
        {
            "geometryType": "esriGeometryEnvelope",
            "geometry": json.dumps(envelope),
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "OBJECTID,Name",
            "returnGeometry": "false",
            "f": "json",
        },
    )
    features = json.loads(_fetch(query, folder / "images.json"))["features"]
    names = sorted(
        f["attributes"]["Name"]
        for f in features
        if f["attributes"]["Name"].startswith("m_")
    )
    if not names:
        raise ValueError("No original NAIP photographs intersect this region")
    info = {
        "dataset": "California USDA NAIP 2022 60 cm four-band",
        "source": NAIP,
        "download_url": url,
        "sha256": hashlib.sha256(geotiff).hexdigest(),
        "bands": ["red", "green", "blue", "near-infrared"],
        "source_images": names,
        "pixels": list(size),
        "credit": "USDA NAIP via California Department of Fish and Wildlife",
    }
    return bands, (tie[3], tie[4], step[0], step[1]), info


def _fill_ground(observed):
    """Retain measured cells; smoothly extend ground through buildings and canopy gaps."""
    if not np.isfinite(observed).any():
        raise ValueError("No measured ground to interpolate")
    filled = observed.copy()
    known = np.isfinite(observed)
    signal = np.where(known, observed, 0)
    for sigma in (2, 8, 32):
        weights = ndimage.gaussian_filter(
            known.astype(np.float32), sigma, mode="constant"
        )
        neighborhood = np.isnan(filled) & (weights > 0.025)
        filled[neighborhood] = (
            ndimage.gaussian_filter(signal, sigma, mode="constant")[neighborhood]
            / weights[neighborhood]
        )
    if np.isnan(filled).any():
        nearest = ndimage.distance_transform_edt(
            np.isnan(filled), return_distances=False, return_indices=True
        )
        filled = filled[tuple(nearest)]
    return filled


class Survey:
    """Build inputs and independent reference observations. Coordinates are local east/south metres."""

    def __init__(
        self,
        grid,
        ground,
        surface,
        ref_ground,
        ref_surface,
        bands,
        photo_transform,
        provenance,
    ):
        self.grid = grid
        self._observed_ground = ground
        self._ground = _fill_ground(ground)
        self._surface = surface
        self._reference_ground = ref_ground
        self._reference_surface = ref_surface
        self._bands = bands
        self._photo_transform = photo_transform
        self.provenance = provenance
        self._roof_support = None
        if bands is None:
            # Keep cohorts of similar-height lidar returns and drop isolated spikes.
            # The halo keeps the rolled border outside the scene and scoring samples.
            votes = np.zeros(surface.shape, dtype=np.uint8)
            valid = np.isfinite(surface)
            for dz, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                           (0, 1), (1, -1), (1, 0), (1, 1)):
                neighbor = np.roll(surface, (dz, dx), axis=(0, 1))
                votes += valid & np.isfinite(neighbor) & (abs(neighbor - surface) <= .85)
            self._roof_support = np.where(valid, votes >= 2, False).astype(np.float32)

    def _sample(self, values, x, z, *, linear=False):
        x, z = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        )
        # Georeferenced raster values are at cell centres (first centre at -31.5 m).
        col = (x.ravel() + HALO) / RESOLUTION - 0.5
        row = (z.ravel() + HALO) / RESOLUTION - 0.5
        sampled = ndimage.map_coordinates(
            values, [row, col], order=int(linear), mode="constant", cval=np.nan
        )
        return sampled.reshape(x.shape)

    def ground(self, x, z):
        return self._sample(self._ground, x, z, linear=True)

    def ground_observations(self, bounds):
        """Direct construction-flight ground cell means for fitting terrain faces."""
        from .terrain_fit import raster_centers

        xy = raster_centers(bounds, RESOLUTION, (0.5 * RESOLUTION - HALO,) * 2)
        return xy, self.observed_ground(xy[:, 0], xy[:, 1])

    def surface_observations(self, bounds):
        """Return native construction-flight surface samples without filling gaps."""
        from .terrain_fit import raster_centers

        xy = raster_centers(bounds, RESOLUTION, (0.5 * RESOLUTION - HALO,) * 2)
        return xy, self.surface(*xy.T)

    def observed_ground(self, x, z):
        return self._sample(self._observed_ground, x, z)

    def surface(self, x, z):
        return self._sample(self._surface, x, z)

    def reference_surface(self, x, z):
        return self._sample(self._reference_surface, x, z)

    holdout_surface = reference_surface

    def reference_ground(self, x, z):
        return self._sample(self._reference_ground, x, z)

    def roof_support(self, x, z):
        """Screen isolated surface returns when the adapter has no spectral data."""
        if self._roof_support is None:
            return None
        return self._sample(self._roof_support, x, z) == 1

    def _pixels(self, x, z):
        lon, lat = self.grid.lonlat(*np.broadcast_arrays(x, z))
        west, north, dx, dy = self._photo_transform
        rows = np.floor((north - lat) / dy).astype(np.int64)
        cols = np.floor((lon - west) / dx).astype(np.int64)
        valid = (
            (rows >= 0)
            & (rows < self._bands.shape[0])
            & (cols >= 0)
            & (cols < self._bands.shape[1])
        )
        pixels = np.zeros(rows.shape + (4,), dtype=np.uint8)
        pixels[valid] = self._bands[rows[valid], cols[valid]]
        return pixels

    def color(self, x, z):
        return None if self._bands is None else self._pixels(x, z)[..., :3]

    def nir(self, x, z):
        return None if self._bands is None else self._pixels(x, z)[..., 3]


def _berkeley_survey(grid, cache_dir, *, imagery=True):
    """Load immutable survey snapshots with optional orthophotography."""
    cache = Path(cache_dir) / "survey"
    with ThreadPoolExecutor(max_workers=3) as pool:
        primary = pool.submit(_cached_scan, grid, cache, PRIMARY)
        prior = pool.submit(_cached_scan, grid, cache, REFERENCE)
        photograph = pool.submit(_photograph, grid, cache) if imagery else None
        ground, surface, pinfo = primary.result()
        refground, refsurface, rinfo = prior.result()
        bands, transform, image_info = photograph.result() if photograph else (None, None, None)
    region = (slice(HALO, -HALO), slice(HALO, -HALO))
    ground_difference = refground[region] - ground[region]
    both = np.isfinite(ground_difference)
    offsets = ground_difference[both]
    stable_ground = {"both_flights_measured_cells": int(offsets.size)}
    if offsets.size:
        stable_ground.update(
            {
                "median_older_minus_newer_m": round(float(np.median(offsets)), 3),
                "p90_absolute_difference_m": round(
                    float(np.percentile(np.abs(offsets), 90)), 3
                ),
            }
        )
    # A separate consistency check on common low-slope, exposed ground avoids roof edges and canopy.
    # This tests registration, without using the older survey in construction or fitting.
    usable = np.isfinite(ground) & np.isfinite(refground)
    dz, dx = np.gradient(ground)
    low_slope = (
        (np.hypot(dx, dz) < 0.15)
        & (surface - ground < 0.35)
        & (refsurface - refground < 0.35)
    )
    screened = (low_slope & ndimage.binary_erosion(usable))[region]
    if screened.any():
        stable_ground.update(
            {
                "exposed_low_slope_cells": int(screened.sum()),
                "exposed_median_offset_m": round(
                    float(np.median(ground_difference[screened])), 3
                ),
                "exposed_p90_abs_m": round(
                    float(np.percentile(np.abs(ground_difference[screened]), 90)), 3
                ),
            }
        )

    def summarize(info):
        return {k: v for k, v in info.items() if k != "raw_sha256"} | {
            "snapshot_manifest_sha256": hashlib.sha256(
                json.dumps(info["raw_sha256"], sort_keys=True).encode()
            ).hexdigest()
        }

    provenance = {
        "primary_lidar": summarize(pinfo),
        "surface_survey_end_year": 2021,
        "evaluation_only_lidar": summarize(rinfo),
        "observed_ground_comparison": stable_ground,
        "raster_cell_metres": RESOLUTION,
        "observations_halo_metres": HALO,
        "reference_role": "independent 2018–19 flight, evaluation only",
        "primary_metadata": "https://www.fisheries.noaa.gov/inport/item/71712",
        "reference_metadata": "https://www.fisheries.noaa.gov/inport/item/58957",
        "ground_fill": "normalized convolution, then nearest ground for remaining unsupported cells",
    }
    if imagery:
        provenance["naip"] = image_info
    else:
        provenance["roof_support"] = "lidar surface cells with at least two similar-height neighboring returns"
    return Survey(
        grid, ground, surface, refground, refsurface, bands, transform, provenance
    )


def prepare_survey(grid, cache_dir, source="auto", *, imagery=True):
    """Select normalized observations by registered coverage, independently of mesh policy."""
    from .grid import BERKELEY

    if source not in {"auto", "alameda", "global"}:
        raise ValueError(f"Unknown survey source: {source}")
    w, s, e, n = grid.bounds
    west, south, east, north = BERKELEY
    # The area currently verified for all three high-resolution products.
    covered = west <= w < e <= east and south <= s < n <= north
    if source == "alameda" or (source == "auto" and covered):
        return _berkeley_survey(grid, cache_dir, imagery=imagery)
    from .global_survey import prepare_global_survey

    return prepare_global_survey(grid, cache_dir)
