"""Inferred road dressing: lane paint, crosswalks, signals, guard rails and street objects.

Road lines, lane counts and crossing/signal positions come from OpenStreetMap.
Paint dimensions, fence placement and signal shapes are estimates in a Korean style.
"""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from .mapdata import POINT_PROPS, Feature, _measure

DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified"}
MAJOR = {"trunk", "primary", "secondary"}
CROSSWALK_WIDTH = 5.0


def _highway(feature):
    return feature.tags.get("highway", "").removesuffix("_link")


def _at_grade(feature):
    tags = feature.tags
    return (feature.kind == "road" and feature.centerline is not None and tags.get("tunnel", "no") == "no"
            and tags.get("layer", "0") == "0" and tags.get("level", "0") == "0")


def _lines(geometry):
    return [p for p in shapely.get_parts(geometry) if p.geom_type == "LineString" and p.length > 0.5]


def _width(road):
    return road.geometry.area / road.centerline.length


def _junctions(roads):
    """Disks where three or more road arms share a mapped vertex."""
    arms, size = defaultdict(int), defaultdict(float)
    for road in roads:
        coords = list(road.centerline.coords)
        for i, point in enumerate(coords):
            key = tuple(np.round(point, 2))
            arms[key] += 1 if i in (0, len(coords) - 1) else 2
            size[key] = max(size[key], _width(road))
    return shapely.union_all([Point(k).buffer(size[k] / 2 + 3) for k, n in arms.items() if n >= 3])


def _direction(line, station):
    a = line.interpolate(max(0, station - 1))
    b = line.interpolate(min(line.length, station + 1))
    step = np.array([b.x - a.x, b.y - a.y])
    return step / max(np.linalg.norm(step), 1e-9)


def _nearest(roads, point, limit=6.0):
    best = min(roads, key=lambda r: r.centerline.distance(point), default=None)
    return best if best is not None and best.centerline.distance(point) <= limit else None


def _zebra(path, half):
    """Bars spaced along the walking path, long in the driving direction."""
    return [substring(path, s, min(s + 0.5, path.length)).buffer(half, cap_style="flat")
            for s in np.arange(0.3, path.length - 0.3, 1.0)]


def _furnish(scenery, roads, houses, carriageway, openings, road_nodes, existing):
    """Line the sidewalks with trees, lamps and street furniture at assumed spacings."""
    added, taken = [], [f.geometry for f in existing if f.kind in POINT_PROPS]
    keep_out = shapely.union_all([houses.buffer(0.7), carriageway.buffer(0.5), openings])
    shapely.prepare(keep_out)

    def put(ident, kind, spot, along, gap, tags=None):
        if (not scenery.bounds.covers(spot) or keep_out.intersects(spot)
                or any(spot.distance(p) < gap for p in taken)):
            return
        taken.append(spot)
        added.append(Feature(ident, kind, "", spot, {"toward_x": str(along[0]), "toward_z": str(along[1]),
                                                     "inferred_from": "sidewalk spacing", **(tags or {})}))

    def row(road, name, kind, offset, spacing, start, gap, tags=None):
        line, width = road.centerline, _width(road)
        for k, station in enumerate(np.arange(start, line.length, spacing)):
            along = _direction(line, station)
            right = np.array([-along[1], along[0]])
            center = np.array(line.interpolate(station).coords[0])
            for side in (-1, 1):
                spot = Point(center + right * side * (width / 2 + offset))
                put(f"{road.id}-{name}{side}-{k}", kind, spot, along, gap, tags)

    # Station exits first so the repeating objects make room for them.
    for ident, point, tags in road_nodes:
        if tags.get("railway") != "subway_entrance":
            continue
        road = _nearest(roads, point, 40.0)
        along = _direction(road.centerline, road.centerline.project(point)) if road else (1.0, 0.0)
        if scenery.bounds.covers(point) and not houses.intersects(point) and not carriageway.intersects(point):
            taken.append(point)
            added.append(Feature(f"{ident}-exit", "subway_entrance", "", point,
                                 {"toward_x": str(along[0]), "toward_z": str(along[1])}))

    ordered = sorted(roads, key=lambda f: (_highway(f) not in MAJOR, f.id))
    for road in ordered:
        if _highway(road) in MAJOR:
            if "강남대로" in road.tags.get("name", ""):
                row(road, "media", "media_pole", 2.6, 32.0, 11.0, 4.0)
            row(road, "tree", "tree", 1.4, 8.0, 3.0, 3.0, {"height": "6.5", "diameter_crown": "3.4"})
            row(road, "lamp", "lamp", 1.0, 26.0, 7.0, 1.5, {"height": "8"})
            row(road, "bench", "bench", 3.2, 34.0, 19.0, 2.5, {"backrest": "yes"})
            row(road, "bin", "waste_basket", 3.2, 34.0, 21.5, 1.0)
            row(road, "planter", "planter", 4.4, 14.0, 9.0, 2.5)
        else:
            row(road, "lamp", "lamp", 0.8, 20.0, 6.0, 2.0, {"height": "6"})
            row(road, "planter", "planter", 1.2, 17.0, 12.0, 2.5)
            row(road, "bollard", "bollard", 0.7, 7.0, 3.5, 1.2)

    # Wide paved squares: a loose grid of trees with seats, clear of walking routes.
    paths = shapely.union_all([f.centerline.buffer(2.2) for f in scenery.features
                               if f.kind in {"road", "steps"} and f.centerline is not None])
    near = shapely.union_all([r.geometry for r in roads]).buffer(35)
    west, north, east, south = scenery.bounds.bounds
    for i, x in enumerate(np.arange(west + 4, east, 9.0)):
        for j, z in enumerate(np.arange(north + 4, south, 9.0)):
            spot = Point(x + (j % 2) * 3.0, z)
            if not near.covers(spot) or paths.intersects(spot) or houses.distance(spot) < 3:
                continue
            kind = ("tree", "planter", "tree", "bench")[(i + 2 * j) % 4]
            tags = {"height": "5.5", "diameter_crown": "3.0"} if kind == "tree" else {"backrest": "yes"}
            put(f"square-{i}-{j}", kind, spot, (1.0, 0.0), 4.0, tags)
    return added


def dress_roads(scenery, buildings):
    """Return scenery with added markings, fences and signals, and a count report."""
    roads = [f for f in scenery.features if _at_grade(f) and _highway(f) in DRIVABLE]
    if not roads:
        return scenery, {"roads": 0}
    carriageway = shapely.union_all([r.geometry for r in roads])
    houses = shapely.union_all([p for _, p, _ in buildings])
    junctions = _junctions(roads)
    white, yellow, crossings, added = [], [], [], []
    road_nodes = sorted(n for n in scenery.road_nodes if scenery.bounds.intersects(n[1]))

    for feature in scenery.features:
        if not (_at_grade(feature) and any(feature.tags.get(k) == "crossing" for k in ("footway", "cycleway", "path"))):
            continue
        crossings.append(feature.centerline.buffer(CROSSWALK_WIDTH / 2, cap_style="flat"))
        # The ordinary compiler paints specific patterns; fill in the generic or untagged ones.
        if (feature.tags.get("crossing:markings") in (None, "yes")
                and feature.tags.get("crossing") != "unmarked"):
            white.extend(shapely.intersection(_zebra(feature.centerline, CROSSWALK_WIDTH / 2), carriageway))

    # Mapped crossing points without a mapped crossing path.
    for ident, point, tags in road_nodes:
        if tags.get("highway") != "crossing" or tags.get("crossing") == "unmarked":
            continue
        road = _nearest(roads, point, 1.0)
        if road is None or any(c.intersects(point) for c in crossings):
            continue
        station = road.centerline.project(point)
        along = _direction(road.centerline, station)
        across = np.array([-along[1], along[0]]) * (_width(road) / 2)
        center = np.array(road.centerline.interpolate(station).coords[0])
        path = LineString([center - across, center + across])
        crossings.append(path.buffer(CROSSWALK_WIDTH / 2, cap_style="flat"))
        white.extend(shapely.intersection(_zebra(path, CROSSWALK_WIDTH / 2), carriageway))

    walks = shapely.union_all(crossings)
    openings = shapely.union_all([junctions, walks.buffer(1.5)])
    paint_gaps = shapely.union_all([junctions, walks.buffer(0.6)])

    def paint(bucket, line, width):
        for piece in _lines(line):
            stripe = piece.buffer(width / 2, cap_style="flat").difference(paint_gaps)
            if not stripe.is_empty:
                bucket.append(stripe)

    for road in sorted(roads, key=lambda f: f.id):
        line, width, kind = road.centerline, _width(road), _highway(road)
        oneway = road.tags.get("oneway") == "yes"
        lanes = int(_measure(road.tags.get("lanes"), max(1, round(width / 3.1))))
        if lanes >= 2 and (kind != "residential" or "lanes" in road.tags):
            for i in range(1, lanes):
                offset = -width / 2 + i * width / lanes
                if not oneway and i == lanes // 2:
                    for shift in (-0.15, 0.15):
                        paint(yellow, line.offset_curve(offset + shift), 0.12)
                    continue
                for piece in _lines(line.offset_curve(offset)):
                    for start in np.arange(0, piece.length, 8.0):
                        paint(white, substring(piece, start, min(start + 3.0, piece.length)), 0.15)
        if kind in MAJOR:
            edge = max(0.3, width / 2 - 0.3)
            paint(yellow if oneway else white, line.offset_curve(-edge), 0.15)
            paint(white, line.offset_curve(edge), 0.15)
            # Guard rails along the curb, open at junctions, crosswalks, side roads and buildings.
            blocked = shapely.union_all([openings, houses.buffer(0.3), carriageway.buffer(0.15)])
            for side in (-1, 1):
                run = line.offset_curve(side * (width / 2 + 0.35)).difference(blocked)
                for j, piece in enumerate(_lines(run.intersection(scenery.bounds))):
                    if piece.length >= 4:
                        added.append(Feature(f"{road.id}-guard{side}-{j}", "fence", "metal",
                                             piece.buffer(0.06, cap_style="flat"),
                                             {"fence_type": "railing", "height": "0.9", "inferred_from": road.id},
                                             piece))

    # Stop lines and signals.
    placed = []
    for ident, point, tags in road_nodes:
        signalled = tags.get("highway") == "traffic_signals" or tags.get("crossing") == "traffic_signals"
        if not signalled or any(point.distance(p) < 12 for p in placed):
            continue
        road = _nearest(roads, point)
        if road is None:
            continue
        placed.append(point)
        line, width = road.centerline, _width(road)
        station = line.project(point)
        forward = _direction(line, station)
        directions = (1,) if road.tags.get("oneway") == "yes" else (1, -1)
        for sign in directions:
            travel = forward * sign
            right = np.array([-travel[1], travel[0]])  # x east, z south
            stop = station - sign * (CROSSWALK_WIDTH / 2 + 1.5)
            if 0 < stop < line.length:
                base = np.array(line.interpolate(stop).coords[0])
                inner = -width / 2 if len(directions) == 1 else 0.3
                bar = LineString([base + right * inner, base + right * (width / 2 - 0.3)])
                white.append(bar.buffer(0.22, cap_style="flat").difference(junctions).intersection(carriageway))
            foot = np.array(line.interpolate(station).coords[0]) + travel * 4 + right * (width / 2 + 0.9)
            spot = Point(foot)
            if houses.intersects(spot) or carriageway.intersects(spot):
                continue
            added.append(Feature(f"{ident}-signal{sign}", "traffic_signal", "", spot,
                                 {"arm": str(round(min(width * 0.6 + 0.9, 9.0), 2)),
                                  "toward_x": str(-right[0]), "toward_z": str(-right[1])}))

    # OpenStreetMap often omits signal points, so also signal each approach to a major junction.
    arms = defaultdict(list)
    for road in sorted(roads, key=lambda f: f.id):
        coords = list(road.centerline.coords)
        for i, vertex in enumerate(coords):
            arms[tuple(np.round(vertex, 2))].append((road, 1 if i in (0, len(coords) - 1) else 2))
    approaches = []
    for key, meeting in sorted(arms.items()):
        major = [road for road, _ in meeting if _highway(road) in MAJOR]
        crossing_road = len({road.tags.get("name", road.id) for road, _ in meeting}) > 1
        if not major or not crossing_road or sum(n for _, n in meeting) < 3:
            continue
        for road in major:
            line, width = road.centerline, _width(road)
            for sign in (1,) if road.tags.get("oneway") == "yes" else (1, -1):
                station = line.project(Point(key)) - sign * 9
                if not 0 < station < line.length:
                    continue
                travel = _direction(line, station) * sign
                right = np.array([-travel[1], travel[0]])
                foot = np.array(line.interpolate(station).coords[0]) + right * (width / 2 + 0.9)
                spot = Point(foot)
                if (not scenery.bounds.intersects(spot) or houses.intersects(spot) or carriageway.intersects(spot)
                        or any(spot.distance(p) < 30 and travel @ d > 0.7 for p, d in approaches)
                        or any(spot.distance(p) < 20 for p in placed)):
                    continue
                approaches.append((spot, travel))
                base = np.array(line.interpolate(station).coords[0])
                bar = LineString([base + right * (-width / 2 + 0.3), base + right * (width / 2 - 0.3)])
                white.append(bar.buffer(0.22, cap_style="flat").intersection(carriageway))
                added.append(Feature(f"{road.id}-approach{len(approaches)}", "traffic_signal", "", spot,
                                     {"arm": str(round(min(width * 0.6 + 0.9, 9.0), 2)),
                                      "toward_x": str(-right[0]), "toward_z": str(-right[1]),
                                      "inferred_from": "major junction"}))

    for name, material, pieces in (("lanes-white", "paint_white", white), ("lanes-yellow", "paint_yellow", yellow)):
        merged = shapely.union_all([p for p in pieces if not p.is_empty], grid_size=1e-3)
        for k, polygon in enumerate(p for p in shapely.get_parts(merged.intersection(scenery.bounds))
                                    if p.geom_type == "Polygon" and p.area > 0.05):
            added.append(Feature(f"inferred-{name}-{k}", "marking", material, polygon, {}))

    street = _furnish(scenery, roads, houses, carriageway, openings, road_nodes, [*scenery.features, *added])
    added.extend(street)

    features = sorted([*scenery.features, *added], key=lambda f: f.id)
    index = STRtree([f.geometry.buffer(10) if f.kind in POINT_PROPS else f.geometry for f in features])
    report = dict(roads=len(roads), crosswalks=len(crossings),
                  markings=sum(f.kind == "marking" for f in added),
                  fence_runs=sum(f.kind == "fence" for f in added),
                  signals=sum(f.kind == "traffic_signal" for f in added),
                  street_objects=dict(Counter(f.kind for f in street)))
    return replace(scenery, features=features, index=index), report
