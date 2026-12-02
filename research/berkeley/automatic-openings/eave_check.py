"""Compare a municipal roof outline and archive XY registration to two actual airborne surveys."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from flight_support import load_points
from archival_scale import HERE, similarity
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import PRIMARY, REFERENCE, prepare_survey

SOURCE = "https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/34"


def profile(points, ground, start, end, normal):
    axis = (end - start) / np.linalg.norm(end - start)
    distance = np.linalg.norm(end - start)
    station = (points[:, :2] - start) @ axis
    across = (points[:, :2] - start) @ normal
    height = points[:, 2] - ground(points[:, 0], points[:, 1])
    records = []
    for s in np.arange(3, distance - 3, 1):
        band = (abs(station - s) <= 0.5) & (abs(across) <= 5)
        # The measured roof band for the 54-ft landmark; frozen relative threshold spans ± one 4.57m storey.
        elevated = band & (height > 12) & (height < 21)
        raw = across[elevated]
        if len(raw) < 3:
            continue
        # signed offsets increase outwards, so the high quantile finds the exterior break; avoid isolated points
        records.append(
            {
                "station_m": float(s),
                "returns": int(len(raw)),
                "roof_return_outer_q95_offset_m": float(np.quantile(raw, 0.95)),
            }
        )
    edges = np.array([e["roof_return_outer_q95_offset_m"] for e in records])
    return {
        "probed_stations": len(np.arange(3, distance - 3, 1)),
        "eligible_stations": len(edges),
        "q10_q50_q90_outer_offset_m": np.quantile(edges, [0.1, 0.5, 0.9]).tolist()
        if len(edges)
        else [],
        "stations": records,
    }


def main(city_file):
    grid = Grid()
    buildings, _, _ = load_map(grid, Path(".cache/osm"))
    poly = next(p for k, p, t in buildings if k == "w24025040")
    osm = np.asarray(poly.exterior.coords)
    q = json.loads(city_file.read_bytes())
    assert len(q["features"]) == 1
    feature = q["features"][0]
    ring = np.array(feature["geometry"]["rings"][0])
    xy = np.stack(grid.project(ring[:, 0], ring[:, 1]), axis=1)
    city = Polygon(xy)
    assert city.contains(poly.centroid)
    # Select the longest edge on the west side within 12 degrees of the west OSM long wall.
    osm_axis = (osm[5] - osm[4]) / np.linalg.norm(osm[5] - osm[4])
    options = []
    for a, b in zip(xy[:-1], xy[1:], strict=True):
        length = np.linalg.norm(b - a)
        if (
            length > 0
            and abs(osm_axis @ (b - a) / length) > np.cos(np.deg2rad(12))
            and (a[0] + b[0]) / 2 < poly.centroid.x
        ):
            options.append((length, a, b))
    length, a, b = max(options, key=lambda item: item[0])
    a, b = (a, b) if (b - a) @ osm_axis > 0 else (b, a)
    axis = (b - a) / length
    normal = np.array([-axis[1], axis[0]])
    if (np.array(poly.centroid.coords)[0] - (a + b) / 2) @ normal > 0:
        normal = -normal
    cfg = json.loads((HERE / "archival-registration.json").read_bytes())
    train = cfg["fit_plan_xy_to_osm_vertex"]
    A, shift = similarity(np.array([p for p, i in train]), osm[[i for p, i in train]])
    # At this drawing scale, markers are the outer edge of the printed pier band,
    # not an observation of a glazing plane. Only compare explicitly documented surfaces.
    plan_prior = np.array([[437.0, 526.0], [883.0, 534.0]]) @ A + shift
    prior_to_roof = [float((p - a) @ normal) for p in plan_prior]
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    flights = {}
    for flight in (PRIMARY, REFERENCE):
        pts, n = load_points(grid, poly, flight)
        flights[flight] = {"nodes": n, **profile(pts, survey.ground, a, b, normal)}
    left = {
        r["station_m"]: r["roof_return_outer_q95_offset_m"]
        for r in flights[PRIMARY]["stations"]
    }
    right = {
        r["station_m"]: r["roof_return_outer_q95_offset_m"]
        for r in flights[REFERENCE]["stations"]
    }
    common = sorted(left.keys() & right.keys())
    delta = np.abs([left[k] - right[k] for k in common])
    return {
        "municipal_source": SOURCE,
        "municipal_object_id": feature["attributes"]["OBJECTID"],
        "city_query_sha256": hashlib.sha256(city_file.read_bytes()).hexdigest(),
        "source_describes": "Pictometry visible roof edges from 2017 imagery, 2018 QA, two-dimensional",
        "footprint_iou_city_vs_osm": city.intersection(poly).area
        / city.union(poly).area,
        "long_west_city_segment": {
            "endpoints_m": [a.tolist(), b.tolist()],
            "outward_normal": normal.tolist(),
            "length_m": length,
        },
        "signed_approx_archival_colonnade_outer_pier_edge_vs_city_roof_m": prior_to_roof,
        "flights": flights,
        "overlapping_stations": len(common),
        "interflight_absolute_edge_difference_median_p90_m": np.quantile(
            delta, [0.5, 0.9]
        ).tolist()
        if common
        else [],
        "window_plane_grade": "Roof eaves, column edges and glazing are distinct physical surfaces. All points in the high elevation band can include vegetation. No georeferenced contemporary glass or sill was recovered.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(main(a.city), sort_keys=True, indent=2) + "\n")
