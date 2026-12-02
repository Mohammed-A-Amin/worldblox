"""Compare candidate centers with the city's older partial field inventory."""

import hashlib
import json
from pathlib import Path

import numpy as np
import requests
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

URL = "https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/9/query"


def field_observations(grid, cache):
    params = {
        "geometry": ",".join(map(str, grid.bounds)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "outSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "where": "ICON_TYPE='T' AND Date_Removed IS NULL",
        "outFields": "OBJECTID,ICON_TYPE,Date_Removed,SPREAD_FT,Horz_Prec,GPS_Date",
        "orderByFields": "OBJECTID",
        "returnGeometry": "true",
        "f": "geojson",
    }
    path = Path(cache) / "tree-overhang" / "berkeley-inventory.geojson"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        response = requests.get(URL, params=params, timeout=40)
        response.raise_for_status()
        rows = response.json()
        if rows.get("type") != "FeatureCollection" or rows.get("exceededTransferLimit"):
            raise ValueError("Incomplete field inventory response")
        path.write_bytes(response.content)
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "7fc23ee3baeb76d7ca8531675e8b72d95a3eaae2d6c86b9bd2be7e77d145444e"
    ):
        raise ValueError("City tree inventory has changed since the field trial")
    rows = json.loads(raw)["features"]
    xy = np.array([r["geometry"]["coordinates"][:2] for r in rows], dtype=float)
    x, z = grid.project(*xy.T)
    inside = (x >= 0) & (z >= 0) & (x <= grid.width) & (z <= grid.height)
    return np.column_stack((x[inside], z[inside])), {
        "url": requests.Request("GET", URL, params=params).prepare().url,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "returned": len(rows),
        "in_rectangle": int(inside.sum()),
    }


def matched_stems(inventory, centers):
    if not len(centers):
        return {}
    distances = cdist(inventory, centers)
    result = {}
    for tolerance in (3, 5, 8):
        # Invalid edges incur more cost than all valid distances combined.
        cost = np.where(
            distances <= tolerance, distances, (len(inventory) + 1) * tolerance
        )
        r, c = linear_sum_assignment(cost)
        actual = distances[r, c]
        actual = actual[actual <= tolerance]
        result[f"within_{tolerance}m"] = {
            "one_to_one_matches": len(actual),
            "median_distance_m": float(np.median(actual)) if len(actual) else None,
        }
    return result
