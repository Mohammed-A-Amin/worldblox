"""Measure coverage of public campus surfaces and check spectral contrast on exposed ground."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform

from worldblox.grid import Grid
from worldblox.survey import prepare_survey

SERVICE = "https://services8.arcgis.com/xO7xc7eouQslhc8a/arcgis/rest/services/UC_Berkeley_basemap_no_buildings_simplified_high_contrast/FeatureServer"
LAYERS = {12: "class", 14: "factype", 18: "WTRTYPE", 38: "StreetName"}


def collect(layer, grid):
    cache = Path(".cache/campus-surface-audit")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"berkeley-{layer}.geojson"
    if not path.exists():
        url = f"{SERVICE}/{layer}/query"
        params = {
            "where": "1=1",
            "geometryType": "esriGeometryEnvelope",
            "geometry": ",".join(map(str, grid.bounds)),
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
        }
        ids = requests.get(
            url, params={**params, "f": "json", "returnIdsOnly": "true"}, timeout=30
        ).json()["objectIds"]
        features = []
        for start in range(0, len(ids), 80):
            chunk = sorted(ids)[start : start + 80]
            result = requests.get(
                url,
                params={
                    "f": "geojson",
                    "where": "1=1",
                    "objectIds": ",".join(map(str, chunk)),
                    "outFields": LAYERS[layer],
                    "outSR": 4326,
                    "returnGeometry": "true",
                },
                timeout=45,
            )
            result.raise_for_status()
            fetched = result.json()["features"]
            if len(fetched) != len(chunk):
                raise ValueError("Incomplete spatial query")
            features.extend(fetched)
        path.write_text(json.dumps(features, sort_keys=True))
    return json.loads(path.read_bytes()), hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    grid = Grid()
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    x, z = np.meshgrid(np.arange(2, grid.width, 4), np.arange(2, grid.height, 4))
    x, z = x.ravel(), z.ravel()
    red = survey.color(x, z)[:, 0].astype(float)
    nir = survey.nir(x, z).astype(float)
    height = survey.surface(x, z) - survey.observed_ground(x, z)
    visible = np.isfinite(height) & (height >= -0.5) & (height < 1) & (red + nir > 0)
    ndvi = (nir - red) / np.maximum(red + nir, 1)
    result = {}
    for layer, field in LAYERS.items():
        fs, digest = collect(layer, grid)
        group = defaultdict(list)
        for f in fs:
            geo = shapely.make_valid(
                transform(grid.project, shape(f["geometry"]))
            ).intersection(grid.polygon)
            if geo.area > 0.01:
                label = f["properties"].get(field) if layer != 38 else "street polygon"
                group[str(label)].append(geo)
        rows = {}
        for label, geoms in group.items():
            geom = shapely.union_all(geoms)
            inside = shapely.contains_xy(geom, x, z) & visible
            rows[label] = {
                "features": len(geoms),
                "area_m2": round(geom.area),
                "tiles_with_area": sum(
                    geom.intersection(t.polygon).area > 1 for t in grid.tiles()
                ),
                "exposed_sample_count": int(inside.sum()),
                "median_ndvi": round(float(np.median(ndvi[inside])), 3)
                if inside.any()
                else None,
            }
        result[layer] = {"sha256": digest, "groups": rows}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
