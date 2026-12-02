"""Check actual Berkeley overlap in the USGS LPC catalog and two recent Bay Area surveys."""

import argparse
import json
import sqlite3
import tempfile
import urllib.parse
import urllib.request
from hashlib import sha256
from pathlib import Path

import shapely
from pyproj import Transformer
from shapely.geometry import box

from worldblox.grid import BERKELEY

INDEX = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/14673/tileindex_ca2025_sanfran_bay_m14673.gpkg"
SF_EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_SanFrancisco_1_B23/ept.json"


def read(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cached-index",
        type=Path,
        help="Reuse a downloaded copy of the NOAA tile index",
    )
    args = parser.parse_args()
    tnm = "https://tnmaccess.nationalmap.gov/api/v1/products?" + urllib.parse.urlencode(
        {
            "datasets": "Lidar Point Cloud (LPC)",
            "bbox": ",".join(map(str, BERKELEY)),
            "max": 100,
            "outputFormat": "JSON",
        }
    )
    products = json.loads(read(tnm))
    if products.get("errors") or products["total"] > 100:
        raise ValueError("Incomplete point cloud product response")
    extent = json.loads(read(SF_EPT))["boundsConforming"]
    bounds = Transformer.from_crs(3857, 4326, always_xy=True).transform_bounds(
        extent[0], extent[1], extent[3], extent[4]
    )
    raw = args.cached_index.read_bytes() if args.cached_index else read(INDEX)
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder) / "tiles.gpkg"
        p.write_bytes(raw)
        with sqlite3.connect(p) as conn:
            table, column, epsg = conn.execute(
                "SELECT table_name,column_name,srs_id FROM gpkg_geometry_columns"
            ).fetchone()
            if not table.isidentifier() or not column.isidentifier():
                raise ValueError("Invalid tile index schema")
            geoms = []
            for (blob,) in conn.execute(f'SELECT "{column}" FROM "{table}"'):
                # GeoPackage binary header: 8 fixed bytes, then optional bounding envelope.
                size = [0, 32, 48, 48, 64][(blob[3] >> 1) & 7]
                geoms.append(shapely.from_wkb(blob[8 + size :]))
    tree = shapely.STRtree(geoms)
    campus = shapely.transform(
        box(*BERKELEY),
        Transformer.from_crs(4326, epsg, always_xy=True).transform,
        interleaved=False,
    )
    result = {
        "campus_bounds_wsen": BERKELEY,
        "usgs_lpc": {
            "url": tnm,
            "total": products["total"],
            "downloadable_count": len(products["items"]),
            "filtered_out": products.get("filteredOut"),
            "titles": sorted(p["title"] for p in products["items"]),
        },
        "san_francisco_2023": {
            "ept_url": SF_EPT,
            "bounds_wsen": bounds,
            "extent_intersects_grid": box(*bounds).intersects(box(*BERKELEY)),
        },
        "bay_delta_2025": {
            "index": INDEX,
            "index_sha256": sha256(raw).hexdigest(),
            "index_epsg": epsg,
            "tiles": len(geoms),
            "intersections": len(tree.query(campus, predicate="intersects")),
            "distance_to_nearest_tile_m": campus.distance(geoms[tree.nearest(campus)]),
        },
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
