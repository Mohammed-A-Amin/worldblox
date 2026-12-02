"""Test smoothly widened road footprints around scored crossings in a full export."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from worldblox.build import compile_region, load_policy
from worldblox.grid import Grid
from worldblox.mapdata import load_map, POINT_PROPS
from worldblox.survey import prepare_survey

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("export", type=Path)
parser.add_argument("scores", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--local-curbs", action="store_true")
parser.add_argument("--all-local", action="store_true")
parser.add_argument("--low-relief", action="store_true")
args = parser.parse_args()
if args.all_local:
    args.local_curbs = True
if args.output.exists():
    parser.error("choose a fresh output")
manifest = json.loads((args.export / "manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
buildings, scenery, src = load_map(grid, Path(".cache/osm"), building_passages=True)
assert src["responses_sha256"] == json.loads((args.export / "sources.json").read_bytes())["map"]["responses_sha256"]
scores = json.loads(args.scores.read_bytes())["pairs" if args.all_local else "scored"]
report = []
for road in scenery.features:
    nearby = [r for r in scores if r["road"] == road.id and r.get("predicted_half_width_m", 0) > r["prior_m"]]
    if args.local_curbs:
        nearby = []
        for row in scores:
            if row["road"] != road.id:
                continue
            observed = min(row["offsets_m"])
            if observed <= row["prior_m"]:
                continue
            point = road.centerline.interpolate(row["station_m"])
            # Nearby asphalt plazas and separately mapped road areas can already span the corridor.
            neighbors = [scenery.features[i] for i in scenery.index.query(point.buffer(observed))]
            existing = unary_union([f.geometry for f in neighbors if f.material == road.material and f.kind in ("road", "area")])
            tangent = np.subtract(road.centerline.interpolate(row["station_m"]+.1).coords[0],
                                  road.centerline.interpolate(max(0,row["station_m"]-.1)).coords[0])
            normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            span = normal * (observed - 0.10)
            segment = LineString([point.coords[0] - span, point.coords[0] + span])
            if not existing.buffer(0.02).covers(segment):
                nearby.append(dict(row, predicted_half_width_m=observed))
    if not nearby:
        continue
    line = road.centerline
    rings = []
    for station in np.linspace(0, line.length, int(np.ceil(line.length)) + 1):
        p = np.array(line.interpolate(station).coords[0])
        tangent = np.subtract(line.interpolate(min(line.length, station + 0.1)).coords[0],
                              line.interpolate(max(0, station - 0.1)).coords[0])
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        width = max(r["prior_m"] + (r["predicted_half_width_m"] - r["prior_m"]) *
                    np.clip((15 - abs(r["station_m"] - station)) / 10, 0, 1) for r in nearby)
        rings.append((p + width * normal, p - width * normal))
    strips = [shapely.make_valid(Polygon([a,b,d,c])) for (a,b),(c,d) in zip(rings,rings[1:])]
    wide = unary_union([road.geometry, *strips])
    extra = wide.difference(road.geometry)
    collisions = [(i,p.intersection(extra).area) for i,p,_ in buildings if p.intersects(extra)]
    if args.local_curbs and collisions:
        occupied = unary_union([p for _,p,_ in buildings if p.intersects(extra)])
        wide = road.geometry.union(extra.difference(occupied))
        extra = wide.difference(road.geometry)
        collisions = [(i,p.intersection(extra).area) for i,p,_ in buildings if p.intersects(extra)]
    report.append(dict(road=road.id, added_m2=extra.area, building_overlap_m2=sum(a for _,a in collisions)))
    road.geometry = wide
scenery.index = STRtree([f.geometry.buffer(8) if f.kind in POINT_PROPS else f.geometry for f in scenery.features])
src["experimental_curb_widths"] = report
scenery.low_relief_paving = args.low_relief
src["low_relief_paving"] = args.low_relief
compile_region(grid,survey,buildings,scenery,src,args.output,load_policy(None,grid,survey),registered_facades=False)
print(report)
