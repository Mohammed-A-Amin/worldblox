"""Sample detailed native ground triangles at the preselected USGS 1 m controls.

From the repository root, after freezing the USGS controls with verify_city.py:

    PYTHONPATH=. python research/transfer/san-francisco/verify_district_elevations.py \
        build/san-francisco-detailed --datum-grids .cache/san-francisco/qa-datum-grids \
        --output build/san-francisco-detailed/independent-ground-usgs.json

The optional datum grid directory holds the two GeoTIFFs linked in
usgs-control-datums.json. Their hashes are verified before use. Running without
the flag reports raw measurements only. All measurements run offline.
"""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pyproj
from pyproj.transformer import AreaOfInterest, TransformerGroup
from shapely import Point

from district_store import digest
from verify_city import point_hits, zone_sources
from verify_district_terrain import child, item_name
from worldblox.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "berkeley/accuracy-pilot"))
from benchmark_native import geometry_columns


def ground_heights(archive, record, points):
    if digest(archive) != record["archived_sha256"]:
        raise ValueError(f"Archive differs from its district record: {archive}")
    with subprocess.Popen(["zstd", "-dcq", "--", archive], stdout=subprocess.PIPE) as proc:
        document = ET.parse(proc.stdout).getroot()
        if proc.wait():
            raise ValueError(f"Cannot decompress {archive}")
    preview = child(child(document, "ReplicatedStorage"), "WorldbloxPreview")
    manifest = json.loads(child(preview, "manifest").findtext("Properties/string[@name='Value']"))
    geo = {item_name(item): item for item in child(preview, "Geometry").findall("Item")}
    hits = defaultdict(list)
    origin = np.asarray(record["shared_origin_studs"])
    scales = np.asarray(record["local_to_shared_scale"])
    for mesh in manifest["meshes"]:
        if not re.fullmatch(r"r\d+_c\d+_ground", mesh["node"]):
            continue
        chunks = sorted(geo[mesh["key"]].findall("Item"), key=item_name)
        data = "".join(chunk.findtext("Properties/string[@name='Value']") for chunk in chunks)
        positions = geometry_columns(mesh, base64.b64decode(data, validate=True))[0]
        xyz = ((positions + mesh["center"]) * scales + origin) * record["meters_per_stud"]
        # The native ground shell has a vertical skirt and a downward-facing base.
        upward = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 1] > 1e-7
        top = xyz[upward]
        for fid, point in points.items():
            hits[fid].extend(point_hits(top, point))
    for fid in points:
        if not hits[fid] or np.ptp(hits[fid]) > .001:
            raise ValueError(f"{record['id']} has missing or conflicting terrain heights at {fid}")
    return {fid: max(hits[fid]) for fid in points}


def navd88_transform(directory, grids, bounds):
    pyproj.network.set_network_enabled(False)
    pyproj.datadir.append_data_dir(str(directory.resolve()))
    operations = TransformerGroup("EPSG:9518", "EPSG:6349", always_xy=True,
                                  area_of_interest=AreaOfInterest(*bounds), allow_ballpark=False)
    if not operations.best_available or not operations.transformers:
        raise ValueError("Verified vertical transformation grids are unavailable")
    transform = operations.transformers[0]
    loaded = {grid.short_name: Path(grid.full_name) for op in transform.operations for grid in op.grids}
    if set(loaded) != set(grids) or any(digest(path) != grids[name]["sha256"] for name, path in loaded.items()):
        raise ValueError("PROJ loaded different geoid grids than the frozen definitions")
    if any(op.has_ballpark_transformation for op in transform.operations):
        raise ValueError("PROJ selected a ballpark transformation")
    return transform


def summarize(rows, field="native_minus_usgs_m"):
    if not rows:
        return {"count": 0}
    err = np.array([row[field] for row in rows])
    return {"count": len(err), "mean_signed_m": float(err.mean()), "mean_absolute_m": float(abs(err).mean()),
            "median_absolute_m": float(np.median(abs(err))), "rmse_m": float(np.sqrt(np.mean(err**2))),
            "max_absolute_m": float(abs(err).max())}


def audit(city, controls, datum_grids=None):
    plan = json.loads((city / "selection.json").read_bytes())
    frame = Grid(plan["frame_bounds_wsen"])
    reference = json.loads(controls.read_bytes())
    datum = json.loads(Path(__file__).with_name("usgs-control-datums.json").read_bytes())
    for name, source in reference["sources"].items():
        if source["etag"] != datum["tiles"][name]["raster_etag"]:
            raise ValueError(f"USGS vertical datum receipt belongs to another source version: {name}")
    transform = navd88_transform(datum_grids, datum["correction_grids"], frame.bounds) if datum_grids else None
    probes = reference["observations"]
    layout = defaultdict(list)
    labels = {probe["id"]: (zone, kind) for (zone, kind), probe in zone_sources(controls.parent).items()}
    for fid, probe in probes.items():
        lon, lat = probe["lon_lat"]
        matches = [district["id"] for district in plan["districts"]
                   for west, south, east, north in [district["bounds_wsen"]]
                   if west <= lon < east and south < lat <= north]
        if len(matches) != 1:
            raise ValueError(f"{fid} belongs to {len(matches)} selected districts")
        layout[matches[0]].append(fid)
    rows, pending, surveys = [], {}, {}
    for district, ids in sorted(layout.items()):
        directory = city / "districts" / district
        if not (directory / "district.json").is_file():
            pending[district] = ids
            continue
        record = json.loads((directory / "district.json").read_bytes())
        survey = json.loads((directory / "sources.json").read_bytes())["survey"]
        surveys[district] = {key: survey[key] for key in ("vertical_datum", "snapshot_sha256",
                              "elevation_posts_by_nominal_resolution_m", "grid_post_spacing_m", "surface_role")}
        points = {fid: Point(*frame.project(*probes[fid]["lon_lat"])) for fid in ids}
        heights = ground_heights(city / record["archive"], record, points)
        for fid in ids:
            zone, kind = labels[fid]
            probe = probes[fid]
            rows.append({"id": fid, "district": district, "area": zone,
                         "sample_location": "inside building footprint" if kind == "roof" else kind,
                         "lon_lat": probe["lon_lat"], "native_ground_m": heights[fid], "usgs_ground_m": probe["elevation_m"],
                         "native_minus_usgs_m": heights[fid] - probe["elevation_m"], "native_place_sha256": record["place_sha256"],
                         "native_vertical_datum": survey["vertical_datum"], "usgs_tile": probe["tile"],
                         "usgs_row_col": [probe["row"], probe["col"]]})
            if transform:
                if survey["vertical_datum"] != "EGM2008":
                    raise ValueError(f"{district} uses another native vertical datum")
                x, y, h = transform.transform(*probe["lon_lat"], heights[fid], errcheck=True)
                inverse = transform.transform(x, y, h, direction="INVERSE", errcheck=True)
                if not np.allclose(inverse, [*probe["lon_lat"], heights[fid]], atol=1e-7, rtol=0):
                    raise ValueError(f"Vertical datum conversion failed its round trip at {fid}")
                rows[-1].update(native_navd88_m=h, datum_correction_m=h-heights[fid], navd88_minus_usgs_m=h-probe["elevation_m"])
    by_area = defaultdict(list)
    for row in rows:
        by_area[row["area"]].append(row)
    return {"controls_sha256": digest(controls), "reference": reference["product"], "frozen_controls": len(probes),
            "method": "Intersect upward-facing native terrain triangles at WGS84 control coordinates after restoring the district origin, axis scales and meters per stud.",
            "interpretation": "The raw summary subtracts USGS bare-earth NAVD88 from native Copernicus EGM2008. A separate NAVD88 summary uses the verified PROJ conversion if requested. No offset was fitted. Buildings and vegetation can affect the coarse surface model.",
            "sample_scope": "Three nearby locations in each of seven mainland areas. The frozen file contains no North Beach or offshore control.",
            "sources": reference["sources"], "usgs_vertical_metadata": datum,
            "native_surveys_by_district": surveys, "pending_districts": pending,
            "datum_transform": ({"method": transform.description, "pipeline": transform.definition,
                                 "published_operation_accuracy_m": transform.accuracy,
                                 "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str,
                                 "ballpark": False, "source_crs": "EPSG:9518", "target_crs": "EPSG:6349"}
                                if transform else None),
            "navd88_summary_m": summarize(rows, "navd88_minus_usgs_m") if transform else None,
            "summary_m": summarize(rows), "areas": {zone: summarize(items) for zone, items in by_area.items()},
            "navd88_areas": ({zone: summarize(items, "navd88_minus_usgs_m") for zone, items in by_area.items()}
                             if transform else None), "points": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", type=Path)
    parser.add_argument("--controls", type=Path, default=Path(".cache/san-francisco/qa-reference-usgs.json"))
    parser.add_argument("--datum-grids", type=Path, help="Directory containing the two official PROJ grids listed in usgs-control-datums.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.city, args.controls, args.datum_grids)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("summary_m", "navd88_summary_m", "pending_districts")}, indent=2))
