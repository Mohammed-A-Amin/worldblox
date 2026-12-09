"""Read public OSM regional snapshots and drape their mapped outdoor features."""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import shapely
import trimesh
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import ConvexHull
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, substring, unary_union
from shapely.strtree import STRtree

from .entrances import index_entrances
from .terrain import TerrainFaces, ground_grid

PAVEMENT_OFFSET_M = 0.20
POINT_PROPS = {"tree", "bench", "lamp", "bollard", "pillar_hydrant", "waste_basket", "traffic_signal",
               "planter", "media_pole", "subway_entrance"}

API = "https://api.openstreetmap.org/api/0.6"
ROAD_WIDTH = {
    "motorway": 10,
    "trunk": 9,
    "primary": 8,
    "secondary": 7.5,
    "tertiary": 7,
    "residential": 6,
    "unclassified": 5,
    "living_street": 4,
    "service": 3.5,
    "pedestrian": 4,
    "cycleway": 2,
    "footway": 1.7,
    "path": 1.4,
    "steps": 1.7,
    "track": 2.8,
}
SURFACE = {
    "concrete": "concrete",
    "concrete:plates": "concrete",
    "asphalt": "asphalt",
    "paving_stones": "pavers",
    "sett": "pavers",
    "brick": "brick",
    "bricks": "brick",
    "wood": "wood",
    "unpaved": "gravel",
    "gravel": "gravel",
    "dirt": "gravel",
    "compacted": "gravel",
    "fine_gravel": "gravel",
    "grass": "grass",
}


def _measure(value, default):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|ft|\')?\s*", str(value))
    if not match:
        return default
    number = float(match[1]) * (0.3048 if match[2] in ("ft", "'") else 1)
    return number if number > 0 else default


def _polygons(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        if geom.area > 1e-5:
            yield geom
    elif geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        for piece in geom.geoms:
            yield from _polygons(piece)


def _read(url, cache_dir, sources):
    target = cache_dir / (sha256(url.encode()).hexdigest()[:24] + ".json")
    if not target.exists():
        request = Request(
            url, headers={"User-Agent": "Worldblox/0.1 regional scene compiler"}
        )
        with urlopen(request, timeout=90) as response:
            raw = response.read()
        json.loads(raw)  # Only publish complete, parseable responses.
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(target)
    raw = target.read_bytes()
    sources[url] = sha256(raw).hexdigest()
    return json.loads(raw)["elements"]


def _map_boxes(bounds, cache_dir, sources):
    w, s, e, n = bounds
    if (e - w) * (n - s) <= 0.2:
        bbox = ",".join(f"{v:.6f}" for v in bounds)
        # Canonical variable precision keeps equal requests cacheable.
        bbox = ",".join(
            f"{float(v):.4f}" if abs(float(v) - round(float(v), 4)) < 1e-8 else v
            for v in bbox.split(",")
        )
        try:
            yield from _read(f"{API}/map.json?bbox={bbox}", cache_dir, sources)
            return
        except HTTPError as exc:
            if (
                exc.code != 400
                or "too many" not in exc.read().decode(errors="replace").lower()
            ):
                raise
    if (e - w) >= (n - s):
        mid = (e + w) / 2
        children = [(w, s, mid, n), (mid, s, e, n)]
    else:
        mid = (n + s) / 2
        children = [(w, s, e, mid), (w, mid, e, n)]
    for child in children:
        yield from _map_boxes(child, cache_dir, sources)


def _outdoor(tags):
    return not (
        tags.get("location") == "underground"
        or tags.get("tunnel", "no") != "no"
        or tags.get("indoor", "no") != "no"
        or tags.get("highway") in ("corridor", "elevator")
        or tags.get("level", "0").startswith("-")
    )


def _pedestrian_passage(tags):
    return (
        tags.get("tunnel") == "building_passage"
        and tags.get("highway") in {"path", "footway", "pedestrian", "steps"}
        and tags.get("level", "0") == tags.get("layer", "0") == "0"
        and _outdoor({k: v for k, v in tags.items() if k != "tunnel"})
    )


def _passage_links(features, nodes, ways):
    by_end = defaultdict(list)
    links = {}
    for f in features:
        if f.kind in {"road", "steps"} and _pedestrian_passage(f.tags):
            links[f.id] = []
            refs = ways[int(f.id[1:])]["nodes"]
            for n in {refs[0], refs[-1]}:
                by_end[n].append(f.id)
    if not links:
        return links
    entrances = {n["id"] for n in nodes
                 if n.get("tags", {}).get("entrance") in {"yes", "main", "secondary", "service"}
                 and n["tags"].get("level", "0") == "0" and _outdoor(n["tags"])}
    wall_doors = set()
    for way in ways.values():
        if _building(way.get("tags", {})):
            wall_doors.update(entrances.intersection(way["nodes"]))
    for f in features:
        if (f.kind != "road" or f.tags.get("highway") not in {"path", "footway", "pedestrian"}
                or not _outdoor(f.tags) or f.tags.get("level", "0") != "0" or f.tags.get("layer", "0") != "0"):
            continue
        refs = ways[int(f.id[1:])]["nodes"]
        owners = set()
        for start, end in ((refs[0], refs[-1]), (refs[-1], refs[0])):
            if f.centerline.length <= 2 or end in wall_doors:
                owners.update(by_end.get(start, ()))
        for owner in owners:
            links[owner].append(f)
    return links


def _building(tags):
    return any(tags.get(k, "no") != "no" for k in ("building", "building:part"))


def _area_material(tags):
    if tags.get("natural") == "water" or tags.get("leisure") == "swimming_pool":
        return "water"
    if (
        tags.get("natural") in ("wood", "scrub", "shrubbery", "grassland", "wetland")
        or tags.get("landuse") in ("grass", "meadow", "forest", "recreation_ground")
        or tags.get("leisure") in ("pitch", "garden")
    ):
        return SURFACE.get(tags.get("surface"), "grass")
    if tags.get("amenity") == "parking" and tags.get("parking", "surface") == "surface":
        return SURFACE.get(tags.get("surface"), "asphalt")
    if (
        tags.get("place") == "square"
        or tags.get("area:highway")
        or tags.get("area") == "yes"
        and tags.get("highway")
    ):
        return SURFACE.get(tags.get("surface"), "pavers")
    return None


def _surface_candidate(tags, *, building_passages=False):
    return (
        tags.get("type") == "multipolygon"
        and (_outdoor(tags) or (building_passages and _pedestrian_passage(tags)))
        and (_building(tags) or _area_material(tags))
    )


def _rings(lines):
    if not lines:
        return []
    # Joining member ways first also handles split rings with alternating directions.
    return [Polygon(piece.exterior) for piece in polygonize(lines)]


def _relation_polygon(rel, lines):
    outer, inner = [], []
    for mem in rel.get("members", []):
        if mem["type"] != "way":
            continue
        line = lines.get(mem["ref"])
        if line is None:
            continue
        if mem.get("role") in ("", "outer"):
            outer.append(line)
        elif mem.get("role") == "inner":
            inner.append(line)
    shells = _rings(outer)
    if not shells:
        return None
    # Apply holes to their containing outer. A separate outer island inside a
    # lake/courtyard must stay present when its parent's hole is subtracted.
    holes = _rings(inner)
    cut = defaultdict(list)
    for hole in holes:
        owners = [(s.area, i) for i, s in enumerate(shells) if s.covers(hole)]
        if owners:
            cut[min(owners)[1]].append(hole)
    pieces = [
        s.difference(unary_union(cut[i])) if i in cut else s
        for i, s in enumerate(shells)
    ]
    return shapely.make_valid(unary_union(pieces))


@dataclass
class Feature:
    id: str
    kind: str
    material: str
    geometry: object
    tags: dict
    centerline: object = None
    deck_plane: tuple[float, float, float] | None = None
    deck_rails: tuple = ()


@dataclass
class Scenery:
    features: list
    index: STRtree
    bounds: object
    entrances: dict = field(default_factory=dict)
    passage_links: dict = field(default_factory=dict)
    low_relief_paving: bool = False
    deck_surfaces: dict = field(default_factory=dict)
    bridge_approaches: dict = field(default_factory=dict)
    road_nodes: tuple = ()
    walkable_wood: frozenset[str] = frozenset()


def attached_path_canopies(buildings, scenery):
    """Index roof-only outlines where an attached wall and a ground route are mapped."""
    walls = [
        (fid, p)
        for fid, p, tags in buildings
        if tags.get("building:part", tags.get("building"))
        not in {"roof", "carport", "bridge"}
    ]
    index = STRtree([p for _, p in walls])
    candidates = {}
    for fid, poly, tags in buildings:
        if (
            tags.get("building") != "roof"
            or tags.get("building:part", "no") != "no"
            or tags.get("layer", "0") not in {"0", "1"}
            or tags.get("location") == "roof"
            or any(k in tags for k in ("min_height", "building:min_level"))
        ):
            continue
        attached = sorted(
            walls[i][0]
            for i in index.query(poly)
            if poly.boundary.intersection(walls[i][1].boundary).length >= 0.5
        )
        if not attached:
            continue
        inside = poly.buffer(-0.2)
        routes = []
        for i in scenery.index.query(inside):
            f = scenery.features[i]
            if (
                f.kind == "road"
                and f.tags.get("highway") in {"footway", "pedestrian", "path"}
                and f.tags.get("layer", "0") == f.tags.get("level", "0") == "0"
                and f.centerline.intersection(inside).length >= 1
            ):
                routes.append(f.id)
        if routes:
            candidates[fid] = {
                "attached_buildings": attached,
                "pedestrian_ways": sorted(routes),
            }
    return candidates


def _way_geometry(refs, coords):
    if len(refs) < 2 or any(n not in coords for n in refs):
        return None
    return LineString([coords[n] for n in refs])


def _barrier_runs(line, way, objects):
    """Keep mapped gates and entrances open, including at shared way endpoints."""
    nodes = way["nodes"]
    xy = np.asarray(line.coords)
    stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    openings = []
    for node, station in zip(nodes, stations):
        tags = objects["node", node].get("tags", {})
        if tags.get("entrance", "no") == "no" and tags.get("barrier") not in (
            "entrance",
            "gate",
            "lift_gate",
            "swing_gate",
            "kissing_gate",
            "turnstile",
        ):
            continue
        half_opening = _measure(tags.get("width"), 1.2) / 2
        openings.append((station - half_opening, station + half_opening))
    cursor = 0.0
    runs = []
    for start, end in sorted(openings):
        if start > cursor:
            runs.append(substring(line, cursor, start))
        cursor = max(cursor, end)
    if cursor < line.length:
        runs.append(substring(line, cursor, line.length) if cursor else line)
    return runs


def _wall_footprint(line, way, objects, default_width=0.25):
    runs = _barrier_runs(line, way, objects)
    width = _measure(way["tags"].get("width"), default_width)
    return unary_union(
        [run.buffer(width / 2, cap_style="flat", join_style="mitre") for run in runs]
    )


def _buildings_without_overdraw(raw, parent_ids=None):
    parts = [b for b in raw if b[2].get("building:part", "no") != "no"]
    shells = [b for b in raw if b[2].get("building:part", "no") == "no"]
    parents = STRtree([b[1] for b in shells])
    used = defaultdict(list)
    results = []
    for ident, poly, tags in parts:
        candidates = []
        for j in parents.query(poly, predicate="intersects"):
            outer = shells[j][1]
            if outer.intersection(poly).area >= poly.area * 0.96:
                candidates.append((outer.area, int(j)))
        if candidates:
            index = min(candidates)[1]
            used[index].append(poly)
            if parent_ids is not None:
                parent_ids[ident] = shells[index][0]
            tags = {**shells[index][2], **tags}
        results.append((ident, poly, tags))
    for j, (ident, poly, tags) in enumerate(shells):
        geom = poly.difference(unary_union(used[j])) if j in used else poly
        for k, p in enumerate(_polygons(geom)):
            part_id = f"{ident}.{k}" if j in used else ident
            if parent_ids is not None and part_id != ident:
                parent_ids[part_id] = ident
            results.append((part_id, p, tags))
    return sorted(results, key=lambda x: x[0])


def load_map(grid, cache_dir, *, path_entries=False, building_passages=False):
    """Load an OSM snapshot, preserving complete building geometry around the AOI."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    w, s, e, n = grid.bounds
    lon_pad = round(90 / max(10, 111320 * math.cos(math.radians((s + n) / 2))), 4)
    w = (w - lon_pad + 180) % 360 - 180
    e = (e + lon_pad + 180) % 360 - 180
    s, n = max(-90, s - 0.0009), min(90, n + 0.0009)
    boxes = [(w, s, e, n)] if w < e else [(w, s, 180, n), (-180, s, e, n)]
    objects = {}
    for bounds in boxes:
        for obj in _map_boxes(bounds, cache_dir, sources):
            objects[obj["type"], obj["id"]] = obj
    relations = [
        o
        for (kind, _), o in objects.items()
        if kind == "relation" and _surface_candidate(o.get("tags", {}), building_passages=building_passages)
    ]
    for r in relations:
        if any(
            ("way", m["ref"]) not in objects for m in r["members"] if m["type"] == "way"
        ):
            for o in _read(f"{API}/relation/{r['id']}/full.json", cache_dir, sources):
                objects.setdefault((o["type"], o["id"]), o)
    return parse_map_objects(grid, objects, sources, relations, path_entries=path_entries, building_passages=building_passages)


def _join_split_paths(ends, objects):
    """Use the ordinary round bend where a mapped path was split into two ways."""
    repaired = {}
    for node, incident in ends.items():
        if len(incident) != 2:
            continue
        (first, signature, segment), (second, other, following) = incident
        if first is second:
            continue
        if "crossing" in (signature[-1], other[-1]):
            # Carry the sidewalk surface around a bend at a mapped curb. A
            # branching intersection or grade separation needs its own layout.
            if (set((signature[-1], other[-1])) != {"sidewalk", "crossing"}
                    or objects["node", node].get("tags", {}).get("kerb") not in {"flush", "lowered"}
                    or signature[2:5] != ("footway", "0", "0")
                    or other[2:5] != signature[2:5] or signature[0] != other[0]):
                continue
            if signature[-1] == "crossing":
                first, second = second, first
        elif signature != other:
            continue
        width = signature[0]
        bend = LineString([segment[1], segment[0], following[1]])
        joined = bend.buffer(
            width / 2, cap_style="flat", join_style="round", quad_segs=3
        )
        gap = joined.difference(first.geometry.union(second.geometry))
        if gap.area <= 1e-5:
            continue
        # Include a narrow strip of the existing pavement at the join. Unioning
        # only the missing sector leaves coincident edges after tile quantization.
        overlap = joined.intersection(gap.buffer(0.02))
        if overlap.geom_type == "GeometryCollection":
            overlap = shapely.union_all(list(_polygons(overlap)))
        paved = shapely.union(first.geometry, overlap, grid_size=1e-6)
        # A snapped tip can leave a zero-area line attached to the pavement.
        # Remove it before the next junction uses this surface in another overlay.
        if paved.geom_type == "GeometryCollection":
            paved = shapely.union_all(list(_polygons(paved)))
        first.geometry = paved
        repaired[str(node)] = gap.area
    return repaired


def parse_map_objects(grid, objects, sources, relations, *, path_entries=False, building_passages=False):
    """Interpret downloaded or pinned snapshot objects using the same map rules."""
    nodes = [o for (kind, _), o in objects.items() if kind == "node"]
    if nodes:
        x, z = grid.project([o["lon"] for o in nodes], [o["lat"] for o in nodes])
        coords = {o["id"]: (a, b) for o, a, b in zip(nodes, x, z)}
    else:
        coords = {}
    ways = {ident: o for (kind, ident), o in objects.items() if kind == "way"}
    lines = {i: _way_geometry(w["nodes"], coords) for i, w in ways.items()}
    region = box(0, 0, grid.width, grid.height)
    raw, features, consumed = [], [], set()
    path_ends = defaultdict(list)
    route_degree = Counter()

    def add_polygon(ident, geom, tags):
        if geom is None or not geom.intersects(region):
            return
        for k, p in enumerate(_polygons(geom)):
            if not p.intersects(region):
                continue
            fid = ident if k == 0 else f"{ident}:{k}"
            if _building(tags):
                raw.append((fid, p, tags))
            elif material := _area_material(tags):
                kind = (
                    "grove"
                    if tags.get("natural") == "wood" or tags.get("landuse") == "forest"
                    else "area"
                )
                features.append(Feature(fid, kind, material, p, tags))

    for r in relations:
        poly = _relation_polygon(r, lines)
        if poly is not None and not poly.is_empty:
            add_polygon("r" + str(r["id"]), poly, r["tags"])
            for m in r["members"]:
                if m["type"] == "way" and m.get("role") in ("", "outer"):
                    consumed.add(
                        (
                            m["ref"],
                            "building"
                            if _building(r["tags"])
                            else _area_material(r["tags"]),
                        )
                    )
    for i, way in ways.items():
        tags = way.get("tags", {})
        line = lines[i]
        if line is None or not tags or not (_outdoor(tags) or (building_passages and _pedestrian_passage(tags))):
            continue
        fid = "w" + str(i)
        if (tags.get("barrier") == "hedge" and tags.get("area") != "yes"
                and not _building(tags)
                and all(tags.get(k, "0") == "0" for k in ("level", "layer", "level:ref"))):
            footprint = _wall_footprint(line, way, objects, default_width=0.8)
            if footprint.intersects(region):
                features.append(Feature(fid, "hedge", "foliage", footprint, tags, line))
        if (tags.get("barrier") == "fence" and tags.get("fence_type") in {"railing", "bars"}
                and tags.get("material", "metal") in {"metal", "steel", "iron", "wood"}
                and all(tags.get(key, "0") == "0" for key in ("layer", "level", "level:ref"))
                and tags.get("area") != "yes"):
            for j, run in enumerate(_barrier_runs(line, way, objects)):
                shape = run.buffer(0.06, cap_style="flat")
                if run.length > 0.24 and shape.intersects(region):
                    material = "wood" if tags.get("material") == "wood" else "metal"
                    features.append(Feature(f"{fid}:rail{j}", "fence", material, shape, tags, run))
        if (
            tags.get("barrier") == "wall"
            and tags.get("area") != "yes"
            and not _building(tags)
        ):
            footprint = _wall_footprint(line, way, objects)
            if footprint.intersects(region):
                surface = tags.get("material") or tags.get("wall")
                material = (
                    surface
                    if surface in ("concrete", "wood", "brick", "metal", "stone")
                    else "wall"
                )
                features.append(Feature(fid, "wall", material, footprint, tags, line))
        if (tags.get("amenity") == "bicycle_parking" and tags.get("bicycle_parking") == "stands"
                and all(tags.get(key, "0") == "0" for key in ("layer", "level", "level:ref"))
                and not _building(tags)):
            row = _bike_row(line, tags)
            if row is not None:
                extent = row.buffer(0.47)
                if extent.intersects(region):
                    features.append(Feature(fid, "bike_stands", "metal", extent, tags, row))
        if (
            tags.get("amenity") == "bench" and not line.is_closed
            and tags.get("area") != "yes" and not tags.get("barrier")
            and tags.get("material") in {"concrete", "stone", "wood"}
            and not _building(tags) and line.length >= 0.5
        ):
            shape = line.buffer(_measure(tags.get("width"), 0.46) / 2, cap_style="flat", join_style="round")
            if shape.intersects(region):
                features.append(Feature(fid, "bench_way", tags["material"], shape, tags, line))
        if line.is_closed and (_building(tags) or _area_material(tags)):
            if (
                i,
                "building" if _building(tags) else _area_material(tags),
            ) not in consumed:
                add_polygon(fid, shapely.make_valid(Polygon(line.coords)), tags)
            continue
        road = tags.get("highway", "").removesuffix("_link")
        if tags.get("waterway") in ("stream", "river", "canal", "ditch", "drain"):
            width = _measure(
                tags.get("width"), 2.4 if tags["waterway"] == "stream" else 3.0
            )
            kind, material = "waterway", "water"
        elif road in ROAD_WIDTH:
            for a, b in zip(way["nodes"], way["nodes"][1:]):
                if a != b:
                    route_degree[a] += 1
                    route_degree[b] += 1
            default_width = ROAD_WIDTH[road]
            if road in ("motorway", "primary", "secondary", "tertiary", "residential"):
                default_width = _measure(tags.get("lanes"), 0) * 3.1 or default_width
            width = _measure(tags.get("width"), default_width)
            kind = (
                "bridge"
                if tags.get("bridge", "no") != "no"
                else "steps"
                if road == "steps"
                else "road"
            )
            default_mat = (
                "concrete"
                if road in ("steps", "pedestrian", "footway", "cycleway")
                else "gravel"
                if road in ("path", "track")
                else "asphalt"
            )
            material = SURFACE.get(tags.get("surface"), default_mat)
        else:
            continue
        shape = line.buffer(
            np.clip(width, 0.25, 60) / 2,
            cap_style="flat",
            join_style="round",
            quad_segs=3,
        )
        if shape.intersects(region):
            feature = Feature(fid, kind, material, shape, tags, line)
            features.append(feature)
            if (
                kind == "road"
                and road in {"footway", "path", "pedestrian"}
            ):
                signature = (
                    float(np.clip(width, 0.25, 60)),
                    material,
                    road,
                    tags.get("layer", "0"),
                    tags.get("level", "0"),
                    tags.get("footway"),
                )
                for start, near in ((0, 1), (-1, -2)):
                    segment = (line.coords[start], line.coords[near])
                    if segment[0] != segment[1]:
                        path_ends[way["nodes"][start]].append(
                            (feature, signature, segment)
                        )
    joined_paths = _join_split_paths(
        {node: ends for node, ends in path_ends.items() if route_degree[node] == 2}, objects
    )
    for node in nodes:
        tags = node.get("tags", {})
        if not _outdoor(tags):
            continue
        if tags.get("natural") == "tree":
            kind = "tree"
        elif tags.get("amenity") == "bench":
            kind = "bench"
        elif (tags.get("amenity") == "waste_basket"
              and tags.get("waste", "trash") in {"trash", "general", "mixed"}
              and tags.get("level", "0") == tags.get("layer", "0") == "0"
              and tags.get("support", "ground") == "ground"
              and tags.get("covered", "no") == "no"
              and "fixme" not in tags):
            kind = "waste_basket"
        elif tags.get("barrier") == "bollard" and tags.get("bollard:type") != "row":
            kind = "bollard"
        elif tags.get("emergency") == "fire_hydrant" and tags.get("fire_hydrant:type") == "pillar":
            kind = "pillar_hydrant"
        elif tags.get("highway") == "street_lamp":
            kind = "lamp"
        else:
            continue
        point = Point(coords[node["id"]])
        if not point.buffer(8).intersects(region):
            continue
        features.append(Feature("n" + str(node["id"]), kind, "", point, tags))
    road_nodes = tuple(
        (f"n{n['id']}", Point(coords[n["id"]]), n["tags"]) for n in nodes
        if n.get("tags", {}).get("highway") in ("crossing", "traffic_signals")
        or n.get("tags", {}).get("railway") == "subway_entrance"
    )
    parent_ids = {}
    buildings = _buildings_without_overdraw(raw, parent_ids)
    features.sort(key=lambda f: f.id)
    scene = Scenery(
        features,
        STRtree(
            [
                f.geometry.buffer(8)
                if f.kind in POINT_PROPS
                else f.geometry
                for f in features
            ]
        ),
        region,
    )
    scene.road_nodes = road_nodes
    if building_passages:
        scene.passage_links = _passage_links(features, nodes, ways)
    scene.entrances, entrance_stats = index_entrances(
        (n for n in nodes if _outdoor(n.get("tags", {}))),
        coords, buildings, ways, relations, region, path_entries=path_entries,
    )
    stats = dict(Counter(f.kind for f in features))
    return (
        buildings,
        scene,
        {
            "provider": "OpenStreetMap contributors",
            "license": "ODbL 1.0",
            "attribution": "https://www.openstreetmap.org/copyright",
            "responses_sha256": sources,
            "buildings_after_part_resolution": len(buildings),
            "building_parent_ids": parent_ids,
            "scenery_counts": stats,
            "entrance_nodes": entrance_stats,
            "door_relief": "OSM horizontal positions and door types; outward direction from footprint, threshold elevation estimated from local terrain. Closed solids with estimated frame, leaf, material and relief.",
            "path_bends_added_area_m2_by_node": joined_paths,
            "widths": "tagged or estimated by highway class",
            "stair_handrails": "Mapped presence and any tagged side. A generic yes uses one estimated side; height above tread (0.90 m), tubing, material and post spacing are estimates.",
            "hedge_dimensions": "Mapped hedge lines and gate gaps. Untagged widths and heights use 0.8 m and 1.2 m respectively.",
            "wall_dimensions": "Mapped wall centerlines and openings; unless tagged, model a 0.25 m width, 1.2 m height and 1.2 m entrance clearance.",
            "linear_benches": "Open bench ways with explicit seat material retain mapped length and bends. Untagged width, height, seat section and supports are estimated.",
            "bollard_dimensions": "OSM point location. Model standing posts with a 1.0 m height, 0.18 m width and metal unless tagged; retractable and removable posts are shown deployed.",
            "waste_baskets": "Mapped unspecialized ground-level baskets. Open rectangular form, 0.50 m width/depth, 0.85 m height and metal are estimates unless dimensions or material are tagged.",
            "tree_dimensions": "tagged or inferred from measured surface where available",
            "grove_trees": "inferred crown centers at separated height maxima inside mapped woods",
        },
    )


def _drape_cells(shape):
    xy_cells = 12.0
    a, b, c, d = shape.bounds
    xs = np.arange(math.floor(a / xy_cells), math.ceil(c / xy_cells)) * xy_cells
    zs = np.arange(math.floor(b / xy_cells), math.ceil(d / xy_cells)) * xy_cells
    xs, zs = np.meshgrid(xs, zs)
    return shapely.box(
        xs.ravel(), zs.ravel(), xs.ravel() + xy_cells, zs.ravel() + xy_cells
    )


def _surface_boundary(xy, tri):
    edge_columns = [0, 1, 1, 2, 2, 0]
    edges = tri[:, edge_columns].reshape(-1, 2)
    _, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    boundary = first[counts == 1]
    perimeter = edges[boundary]
    vertices, degree = np.unique(perimeter, return_counts=True)
    copies = []
    for vertex in vertices[degree > 2]:
        # Two polygon rings can touch at just one point. Each disconnected fan
        # around that point needs its own side-wall edge in the extruded solid.
        incident = np.flatnonzero((tri == vertex).any(axis=1))
        by_neighbor = defaultdict(list)
        for face in incident:
            for neighbor in tri[face]:
                if neighbor != vertex:
                    by_neighbor[neighbor].append(face)
        remaining = set(incident)
        first_fan = True
        while remaining:
            seed = min(remaining)
            fan = {seed}
            stack = [seed]
            remaining.remove(seed)
            while stack:
                for neighbor in tri[stack.pop()]:
                    for other in by_neighbor.get(neighbor, ()):
                        if other in remaining:
                            remaining.remove(other)
                            fan.add(other)
                            stack.append(other)
            if not first_fan:
                rows = sorted(fan)
                tri[rows] = np.where(tri[rows] == vertex, len(xy) + len(copies), tri[rows])
                copies.append(vertex)
            first_fan = False
    if copies:
        xy = np.vstack([xy, xy[copies]])
        perimeter = tri[:, edge_columns].reshape(-1, 2)[boundary]
    return xy, perimeter


def _draped(shape, survey, offset, fixed_height=None, thickness=0.18, terrain=None):
    """Drape onto survey samples or cut the polygon on the exported terrain facets."""
    if terrain is not None:
        indices = terrain.polygons.query(shape, predicate="intersects")
        cells = terrain.polygons.geometries.take(np.sort(indices))
        fixed_height = terrain.height
    else:
        cells = _drape_cells(shape)
    pieces = shapely.intersection(cells, shape, grid_size=1e-6)
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    if len(triangles) == 0:
        return None
    xy = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3, :].reshape(-1, 2)
    xy, idx = np.unique(xy.round(6), return_inverse=True, axis=0)
    tri = idx.reshape(-1, 3)
    u, v = (xy[tri[:, i]] - xy[tri[:, 0]] for i in (1, 2))
    signed = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    tri = tri[np.abs(signed) > 1e-9].copy()
    flip = signed[np.abs(signed) > 1e-9] > 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    if not len(tri):
        return None
    xy, perimeter = _surface_boundary(xy, tri)
    h = survey.ground(xy[:, 0], xy[:, 1]) if fixed_height is None else fixed_height(xy)
    h = np.asarray(h, dtype=float) + offset
    if not np.isfinite(h).all():
        raise ValueError(
            "OSM surface intersects a terrain sample without finite elevation"
        )
    top = np.column_stack([xy[:, 0], h, xy[:, 1]])
    bottom = top.copy()
    bottom[:, 1] -= thickness
    l, r = perimeter.T
    n = len(top)
    side_one = np.column_stack([r, l, l + n])
    side_two = np.column_stack([r, l + n, r + n])
    return trimesh.Trimesh(
        np.vstack([top, bottom]),
        np.vstack([tri, tri[:, ::-1] + n, side_one, side_two]),
        process=False,
    )


def _clip_convex(mesh, bounds):
    """Clip a convex prop against the tile and close the newly exposed faces."""
    vertices = mesh.vertices
    lo, hi = mesh.bounds
    xmin, zmin, xmax, zmax = bounds
    if hi[0] <= xmin or lo[0] >= xmax or hi[2] <= zmin or lo[2] >= zmax:
        return None
    if xmin <= lo[0] and hi[0] <= xmax and zmin <= lo[2] and hi[2] <= zmax:
        return mesh
    for axis, bound, sign in [(0, xmin, 1), (0, xmax, -1), (2, zmin, 1), (2, zmax, -1)]:
        value = (mesh.vertices[:, axis] - bound) * sign
        if np.all(value >= 0):
            continue
        if np.all(value <= 0):
            return None
        edge = mesh.edges_unique
        hits = edge[(value[edge[:, 0]] * value[edge[:, 1]]) < 0]
        v = mesh.vertices
        i, j = hits.T
        cuts = v[i] + (v[j] - v[i]) * (value[i] / (value[i] - value[j]))[:, None]
        vertices = np.unique(np.vstack([v[value >= 0], cuts]).round(7), axis=0)
        if (
            len(vertices) < 4
            or np.linalg.matrix_rank(vertices - vertices[0], tol=1e-7) < 3
        ):
            return None
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        u, vv, w = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        reverse = (np.cross(vv - u, w - u) * hull.equations[:, :3]).sum(axis=1) < 0
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
        mesh = trimesh.Trimesh(vertices, faces, process=False)
    return mesh


def _bench_hardware(tags):
    """Return estimated hardware in the seat frame for explicitly mapped fittings."""
    for side in (-1, 1):
        if tags.get("backrest") == "yes":
            yield (.055, .22, .05), side * .53, .20, .56
        if tags.get("armrest") == "yes":
            for cross in (-.145, .145):
                yield (.045, .20, .045), side * .68, cross, .59
            yield (.055, .045, .35), side * .68, 0, .70


def _prop(feature, tile, survey, *, support_height=None):
    x, z = feature.geometry.coords[0]
    ground = (float(support_height) if support_height is not None
              else float(np.asarray(survey.ground(np.array([x]), np.array([z]))).ravel()[0]))
    if not np.isfinite(ground):
        return []
    tags = feature.tags
    seed = int.from_bytes(sha256(feature.id.encode()).digest()[:4], "big")
    meshes = []

    def add(material, mesh, dx, dy, dz):
        mesh.apply_translation((x + dx, ground + dy, z + dz))
        mesh = _clip_convex(mesh, tile.bounds)
        if mesh is not None:
            meshes.append((material, mesh))

    def pole(radius, height):
        m = trimesh.creation.cylinder(radius=radius, height=height, sections=8)
        m.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0))
        )
        return m

    if feature.kind == "traffic_signal":
        toward = np.array([float(tags["toward_x"]), float(tags["toward_z"])])
        arm, turn = float(tags["arm"]), math.atan2(-toward[1], toward[0])
        spin = trimesh.transformations.rotation_matrix(turn, (0, 1, 0))

        def block(material, size, along, height, forward=0.0):
            m = trimesh.creation.box(extents=size)
            m.apply_transform(spin)
            # Local +x runs along the arm; local +z crosses it.
            add(material, m, along * toward[0] - forward * toward[1], height,
                along * toward[1] + forward * toward[0])

        add("metal", pole(0.13, 6.2), 0, 3.1, 0)
        block("metal", (arm, 0.14, 0.14), arm / 2, 6.0)
        block("signal_housing", (1.5, 0.48, 0.30), arm - 0.8, 5.65)
        for k, color in enumerate(("signal_red", "signal_amber", "signal_housing", "signal_green")):
            if color != "signal_housing":
                for face in (-0.17, 0.17):
                    block(color, (0.28, 0.28, 0.05), arm - 1.35 + 0.37 * k, 5.65, face)
    elif feature.kind in {"planter", "media_pole", "subway_entrance"}:
        along = np.array([float(tags["toward_x"]), float(tags["toward_z"])])
        spin = trimesh.transformations.rotation_matrix(math.atan2(-along[1], along[0]), (0, 1, 0))

        def slab(material, size, forward, height, side=0.0):
            m = trimesh.creation.box(extents=size)
            m.apply_transform(spin)
            add(material, m, forward * along[0] - side * along[1], height,
                forward * along[1] + side * along[0])

        if feature.kind == "planter":
            slab("concrete", (1.6, 0.5, 0.6), 0, 0.25)
            slab("foliage", (1.4, 0.35, 0.45), 0, 0.66)
        elif feature.kind == "media_pole":
            slab("signal_housing", (1.5, 9.0, 0.35), 0, 4.5)
            screen = ("screen_blue", "screen_pink")[seed % 2]
            for side in (-0.19, 0.19):
                slab(screen, (1.3, 4.2, 0.04), 0, 5.8, side)
                slab("paint_white", (1.3, 0.9, 0.04), 0, 2.6, side)
        else:
            # Low glass canopy over the stairs, with the line colour on a post.
            for side in (-1.5, 1.5):
                slab("metal", (4.8, 1.1, 0.12), 0, 0.55, side)
                for forward in (-2.3, 2.3):
                    slab("metal", (0.14, 2.8, 0.14), forward, 1.4, side)
            slab("signal_housing", (5.2, 0.16, 3.4), 0, 2.88)
            slab("subway_green", (0.22, 3.6, 0.22), 2.7, 1.8, 1.7)
            slab("subway_green", (0.9, 0.9, 0.16), 2.7, 3.9, 1.7)
    elif feature.kind == "tree":
        top = float(np.asarray(survey.surface(np.array([x]), np.array([z]))).ravel()[0])
        inferred = top - ground
        default = (
            inferred
            if np.isfinite(inferred) and 2.5 < inferred < 45
            else 6 + (seed % 600) / 100
        )
        h = np.clip(_measure(tags.get("height"), default), 2.0, 55.0)
        diameter = np.clip(
            _measure(tags.get("diameter_crown"), h * (0.46 + (seed % 15) / 100)),
            1.2,
            15.0,
        )
        add("bark", pole(max(0.11, diameter * 0.045), h * 0.62), 0, h * 0.31, 0)
        crown = trimesh.creation.icosphere(subdivisions=1, radius=1)
        crown.apply_transform(
            trimesh.transformations.rotation_matrix(
                (seed % 360) * np.pi / 180, (0, 1, 0)
            )
        )
        crown.apply_scale((diameter * 0.5, h * 0.35, diameter * 0.47))
        add("foliage", crown, 0, h * 0.65, 0)
    elif feature.kind == "waste_basket":
        h = _measure(tags.get("height"), 0.85)
        w = _measure(tags.get("width"), 0.50)
        d = _measure(tags.get("depth"), w)
        if not (0.20 <= h <= 1.80 and 0.15 <= min(w, d) <= max(w, d) <= 1.50):
            return []
        mat = tags.get("material", "metal")
        mat = mat if mat in {"wood", "concrete", "stone"} else "metal"
        t = min(0.035, min(w, d) / 8)
        add(mat, trimesh.creation.box(extents=(w, t, d)), 0, t / 2, 0)
        for side in (-1, 1):
            add(mat, trimesh.creation.box(extents=(w, h - t, t)),
                0, (h + t) / 2, side * (d - t) / 2)
            add(mat, trimesh.creation.box(extents=(t, h - t, d - 2 * t)),
                side * (w - t) / 2, (h + t) / 2, 0)
    elif feature.kind == "pillar_hydrant":
        # The mapped pillar type establishes the above-ground body. Its profile
        # is estimated; outlet count and bearing need additional observations.
        h = _measure(tags.get("height"), 0.8)
        for radius, bottom, top in ((0.15, 0, 0.12), (0.11, 0.12, 0.81),
                                    (0.14, 0.81, 0.90), (0.09, 0.90, 1.0)):
            add("metal", pole(radius, h * (top - bottom)), 0, h * (bottom + top) / 2, 0)
    elif feature.kind == "bollard":
        h = _measure(tags.get("height"), 1.0)
        diameter = _measure(tags.get("width"), 0.18)
        mat = tags.get("material", "metal")
        mat = "metal" if mat in {"steel", "iron", "stainless_steel"} else mat
        add(mat if mat in {"stone", "wood", "concrete", "metal"} else "metal",
            pole(diameter / 2, h), 0, h / 2, 0)
    elif feature.kind == "lamp":
        h = np.clip(_measure(tags.get("height"), 5.0), 2.0, 15.0)
        add("metal", pole(0.07, h), 0, h / 2, 0)
        shade = trimesh.creation.icosphere(subdivisions=1, radius=0.22)
        add("concrete", shade, 0, h, 0)
    else:
        # OSM direction, when tagged, is clockwise from north in degrees.
        try:
            angle = math.radians(float(tags.get("direction", 0)))
        except ValueError:
            angle = 0.0
        dy, dx = math.sin(angle), math.cos(angle)

        def plank(size, along, across, h, material):
            m = trimesh.creation.box(extents=size)
            m.apply_transform(
                trimesh.transformations.rotation_matrix(-angle, (0, 1, 0))
            )
            add(material, m, along * dx - across * dy, h, along * dy + across * dx)

        plank((1.55, 0.10, 0.46), 0, 0, 0.46, "wood")
        if tags.get("backrest") == "yes":
            plank((1.55, 0.28, 0.07), 0, 0.2, 0.7, "wood")
        for size, along, across, height in _bench_hardware(tags):
            plank(size, along, across, height, "metal")
        for along in (-0.53, 0.53):
            plank((0.1, 0.43, 0.34), along, 0, 0.215, "metal")
    return meshes


def _bridge(feature, shape, survey):
    if feature.deck_plane is not None:
        slope_x, slope_z, intercept = feature.deck_plane
        return _draped(shape, survey, 0, lambda xy: xy[:, 0] * slope_x + xy[:, 1] * slope_z + intercept, thickness=.25)
    line = feature.centerline
    ends = np.array([line.coords[0], line.coords[-1]])
    heights = np.asarray(survey.ground(ends[:, 0], ends[:, 1]))
    if not np.all(np.isfinite(heights)):
        return None

    def interpolate(xy):
        t = shapely.line_locate_point(line, shapely.points(xy), normalized=True)
        return heights[0] + (heights[-1] - heights[0]) * t

    return _draped(shape, survey, 0.38, interpolate)


def _bridge_rails(record, bounds):
    top = np.asarray(record["top_xyz"])
    height = record["height_m"]
    radius = record["radius_m"]
    segments = [(top[0], top[1], radius)]
    count = int(np.ceil(np.linalg.norm(top[1] - top[0]) / 1.8))
    for cap in np.linspace(top[0], top[1], count + 1):
        segments.append((cap - [0, height + .02, 0], cap, min(.06, radius)))
    for start, end, r in segments:
        body = trimesh.creation.cylinder(radius=r, segment=[start, end], sections=8)
        piece = _clip_convex(body, bounds)
        if piece is not None:
            yield piece


def _stair_count(feature):
    default = max(2, feature.centerline.length / 0.36)
    return int(np.clip(_measure(feature.tags.get("step_count"), default), 1, 160))


def _handrail_sides(tags):
    if tags.get("handrail") == "no" or tags.get("level", "0") != "0":
        return ()
    declared = tuple(
        s for s in ("left", "center", "right") if tags.get("handrail:" + s) == "yes"
    )
    if declared or tags.get("handrail") != "yes":
        return declared
    # A generic yes establishes at least one rail. Its side is an estimated dimension.
    return next(
        ((s,) for s in ("right", "left", "center") if "handrail:" + s not in tags), ()
    )


def _bike_row(line, tags):
    """Accept rows whose tagged bike capacity fits a single line of two-sided stands."""
    capacity = tags.get("capacity", "")
    if not re.fullmatch(r"[1-9][0-9]{0,3}", capacity):
        return None
    if line.is_closed:
        poly = Polygon(line)
        if not poly.is_valid or poly.area < 1:
            return None
        a, b, c, d = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
        if np.linalg.norm(b-a) < np.linalg.norm(d-a):
            a, b, c, d = b, c, d, a
        width = np.linalg.norm(d-a)
        if width > 3 or np.linalg.norm(b-a) < 3*width or poly.area < .95*width*np.linalg.norm(b-a):
            return None
        line = LineString([(a+d)/2, (b+c)/2])
    count = (int(capacity)+1)//2
    if not 0.6 <= line.length/count <= 1.5:
        return None
    return line


def _bike_stands(feature, tile, survey):
    row = feature.centerline
    count = (int(feature.tags["capacity"])+1)//2
    nearby = tile.buffer(0.47)
    for i in range(count):
        station = row.length*(i+0.5)/count
        center = np.array(row.interpolate(station).coords[0])
        if not nearby.covers(Point(center)):
            continue
        tangent = np.subtract(row.interpolate(station+.1).coords[0], row.interpolate(station-.1).coords[0])
        length = np.linalg.norm(tangent)
        if length < 1e-6:
            continue
        across = np.array([-tangent[1], tangent[0]])/length
        xy = center + np.array([-.40,-.40,-.33,.33,.40,.40])[:,None]*across
        ground = survey.ground(*xy.T)
        if not np.isfinite(ground).all():
            continue
        top = (ground[0]+ground[-1])/2 + .80
        heights = [ground[0]-.06,top-.07,top,top,top-.07,ground[-1]-.06]
        path = np.column_stack((xy[:,0], heights, xy[:,1]))
        for a,b in zip(path,path[1:]):
            tube = trimesh.creation.cylinder(radius=.025,sections=8,segment=[a,b])
            piece = _clip_convex(tube,tile.bounds)
            if piece is not None:
                yield piece


def _fence_rails(feature, tile, survey):
    # Keep the station sequence in way coordinates across tile cuts. Include
    # each bend so a rail connecting two posts cannot shortcut the mapped line.
    line = feature.centerline
    coords = np.asarray(line.coords)
    bends = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    start, end = (0, line.length) if line.is_ring else (0.06, line.length - 0.06)
    spacing = 0.18 if feature.tags["fence_type"] == "bars" else 1.8
    knots = np.unique(np.r_[start, bends[(bends > start) & (bends < end)], end])
    stations = [start]
    for left, right in zip(knots, knots[1:]):
        stations.extend(np.linspace(left, right, max(1, int(np.ceil((right-left)/spacing)))+1)[1:])
    xz = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    ground = survey.ground(*xz.T)
    height = _measure(feature.tags.get("height"), 1.1)
    feet = np.column_stack((xz[:,0], ground - 0.06, xz[:,1]))
    top = feet + [0, height + 0.06, 0]
    mid = feet + [0, height*0.45 + 0.06, 0]
    posts = zip(feet[:-1], top[:-1]) if line.is_ring else zip(feet, top)
    for segments, radius in ((posts, 0.02 if spacing < 1 else 0.045),
                             (zip(mid, mid[1:]), 0.025), (zip(top, top[1:]), 0.035)):
        for a, b in segments:
            if not np.isfinite([a,b]).all() or np.linalg.norm(b-a) < 1e-5:
                continue
            mesh = trimesh.creation.cylinder(radius=radius, sections=8, segment=[a,b])
            clipped = _clip_convex(mesh, tile.bounds)
            if clipped is not None:
                yield clipped


def _stair_rails(feature, tile, survey, offset_m=PAVEMENT_OFFSET_M):
    line = feature.centerline
    if line.length < 0.6:
        return
    count = _stair_count(feature)
    half_width = feature.geometry.area / (2 * line.length)
    for side in _handrail_sides(feature.tags):
        # Local Z increases south, so a positive GEOS offset lies on the OSM right.
        offset = {"right": 1, "left": -1, "center": 0}[side] * max(0, half_width - 0.12)
        path = line.offset_curve(offset) if offset else line
        for part in shapely.get_parts(path):
            if part.length < 0.6:
                continue
            run = substring(part, 0.08, part.length - 0.08)
            xy = shapely.get_coordinates(shapely.segmentize(run, 1.6))
            stations = shapely.line_locate_point(line, shapely.points(xy))
            indices = np.clip(np.floor(count * stations / line.length), 0, count - 1)
            mid = shapely.get_coordinates(
                shapely.line_interpolate_point(
                    line, (indices + 0.5) * line.length / count
                )
            )
            tread_y = survey.ground(*mid.T) + offset_m
            tops = np.column_stack((xy[:, 0], tread_y + 0.90, xy[:, 1]))
            feet = tops - [0, 0.95, 0]
            for a, b in [*zip(feet, tops), *zip(tops, tops[1:])]:
                delta = b - a
                length = np.linalg.norm(delta)
                if not np.isfinite(length) or length < 0.01:
                    continue
                # Overlap rail joints to avoid coincident end caps after GLB welding.
                extra = 0.007 * delta / length
                tube = trimesh.creation.cylinder(
                    radius=0.032, sections=8, segment=[a - extra, b + extra]
                )
                clipped = _clip_convex(tube, tile.bounds)
                if clipped is not None:
                    yield clipped


def _surface_offset(feature, low_relief):
    if feature.kind == "steps":
        return 0.028 if low_relief else PAVEMENT_OFFSET_M
    if feature.material == "water":
        return 0.07
    if feature.material == "grass":
        return 0.008 if low_relief else 0.04
    if feature.kind == "area":
        return 0.016 if low_relief else 0.13
    return 0.028 if low_relief else PAVEMENT_OFFSET_M


def door_approaches(scenery, grades, survey):
    """Set thresholds on the modeled ground-level route at the outside face of each jamb."""
    from .experiment import mesh_heights

    sources = {}
    stair_surfaces = {}
    for doors in scenery.entrances.values():
        for door in doors:
            point = Point(door.origin + 0.08 * door.normal)
            support = []
            for i in scenery.index.query(point, predicate="intersects"):
                f = scenery.features[i]
                if f.tags.get("level", "0") != "0" or f.tags.get("layer", "0") != "0":
                    continue
                if f.kind == "road" and f.tags.get("highway") in {
                    "footway",
                    "pedestrian",
                    "path",
                }:
                    y = grades[door.node] + _surface_offset(f, scenery.low_relief_paving)
                elif f.kind == "steps" and f.centerline.length >= 0.1:
                    if f.id not in stair_surfaces:
                        meshes = _stairs(f, f.geometry.envelope.buffer(0.1), survey,
                                         _surface_offset(f, scenery.low_relief_paving))
                        stair_surfaces[f.id] = trimesh.util.concatenate(meshes) if meshes else None
                    surface = stair_surfaces[f.id]
                    probes = np.asarray(point.coords)[0] + np.outer(
                        np.linspace(-0.45, 0.45, 5) * door.width, door.axis)
                    heights = mesh_heights(surface, probes) if surface is not None else np.array([np.nan])
                    if np.isfinite(heights).all() and np.ptp(heights) <= 0.02:
                        y = float(np.median(heights))
                    else:
                        # Partial or stepped support cannot determine a full sill.
                        # Retain the previous midpoint placement at these approaches.
                        line = f.centerline
                        count = _stair_count(f)
                        run = line.length / count
                        step = min(int(line.project(point) / run), count - 1)
                        mid = line.interpolate((step + 0.5) * run)
                        y = float(survey.ground(mid.x, mid.y)) + _surface_offset(f, scenery.low_relief_paving)
                else:
                    continue
                if np.isfinite(y):
                    support.append((y, f.id))
            if support:
                grades[door.node], sources[door.node] = max(support)
    return sources


def _stairs(feature, tile, survey, offset_m=PAVEMENT_OFFSET_M):
    line = feature.centerline
    if line.length < 0.1:
        return []
    width = feature.geometry.area / line.length
    steps = _stair_count(feature)
    # Find the small subsequence crossing this tile for a long staircase.
    roofs = []
    for k in range(steps):
        run = substring(line, k * line.length / steps, (k + 1) * line.length / steps)
        tread = run.buffer(
            width / 2, cap_style="flat", join_style="round", quad_segs=3
        ).intersection(tile)
        if tread.is_empty or tread.area < 1e-4:
            continue
        center = run.interpolate(0.5, normalized=True)
        elevation = float(
            np.asarray(
                survey.ground(np.array([center.x]), np.array([center.y]))
            ).ravel()[0]
        )
        if not np.isfinite(elevation):
            continue
        m = _draped(tread, survey, offset_m, lambda xy, y=elevation: np.full(len(xy), y))
        if m is not None:
            roofs.append(m)
    return roofs


def _grove_trees(scenery, tile, survey):
    """Place inferred trees at separated LiDAR canopy maxima inside mapped woods."""
    # All tiles sample the same 2 m lattice. The halo supplies full filter support
    # for crowns centered on the other side of the tile line.
    support = shapely.box(*tile.bounds).buffer(24)
    nearby = [
        scenery.features[i]
        for i in scenery.index.query(support, predicate="intersects")
    ]
    woods = [f.geometry for f in nearby if f.kind == "grove"]
    if not woods:
        return
    forest = unary_union(woods)
    excluded = [f.geometry.buffer(4) for f in nearby if f.kind == "tree"]
    excluded.extend(
        f.geometry for f in nearby if f.kind in ("road", "steps", "bridge", "waterway")
    )
    sampled = forest.intersection(scenery.bounds)
    if excluded:
        sampled = sampled.difference(unary_union(excluded))
    xmin, zmin, xmax, zmax = support.bounds
    east, north = np.meshgrid(
        np.arange(math.floor(xmin / 2) * 2, xmax, 2),
        np.arange(math.floor(zmin / 2) * 2, zmax, 2),
    )
    mask = shapely.contains_xy(sampled, east, north)
    if not np.any(mask):
        return
    x, z = east[mask], north[mask]
    h = survey.surface(x, z) - survey.ground(x, z)
    canopy = np.zeros(mask.shape)
    canopy[mask] = np.where(np.isfinite(h) & (h > 3) & (h < 55), h, 0.0)
    smooth = gaussian_filter(canopy, 0.75)
    # Stable lattice tie-break avoids one tree per cell on a quantized plateau.
    jitter = ((east.astype(int) * 31 + north.astype(int) * 331) % 997) * 1e-8
    peaks = (smooth + jitter) == maximum_filter(smooth + jitter, size=7)
    for row, col in zip(*np.nonzero(peaks & (smooth > 4) & (canopy > 3))):
        x, z = east[row, col], north[row, col]
        if (
            x < tile.bounds[0] - 8
            or x > tile.bounds[2] + 8
            or z < tile.bounds[1] - 8
            or z > tile.bounds[3] + 8
        ):
            continue
        yield Feature(
            f"canopy:{x}:{z}", "tree", "", Point(x, z), {"height": canopy[row, col]}
        )


def _crossing_paint(feature, scenery, tile):
    """Follow the mapped crossing way; constrain inferred paint dimensions to carriageways."""
    tags, line = feature.tags, feature.centerline
    pattern = tags.get("crossing:markings")
    if pattern not in {"lines", "zebra", "zebra:double", "ladder"} or line is None:
        return None
    color = tags.get("crossing:markings:colour", "white")
    if color not in {"white", "yellow"}:
        return None
    near = scenery.index.query(feature.geometry.intersection(tile), predicate="intersects")
    roads = [scenery.features[i] for i in near]
    carriageway = shapely.union_all([
        road.geometry for road in roads
        if road.kind == "road" and road.tags.get("highway", "").removesuffix("_link")
        in {"motorway", "trunk", "primary", "secondary", "tertiary", "residential",
            "unclassified", "living_street", "service"}
        and road.tags.get("layer", "0") == tags.get("layer", "0")
    ]).intersection(feature.geometry).intersection(tile)
    if carriageway.is_empty or carriageway.area < 0.01:
        return None
    # Offsets and stationing use the whole way so neighboring tiles agree on stripe phase.
    half = feature.geometry.area / (2 * line.length)
    strips = []
    if pattern in {"lines", "ladder"}:
        for side in (-1, 1):
            strips.append(line.offset_curve(side * max(0, half - 0.08)).buffer(0.08, cap_style="flat"))
    if pattern != "lines":
        for station in np.arange(0.50, line.length, 1.0):
            start = line.interpolate(station - 0.23)
            end = line.interpolate(min(station + 0.23, line.length))
            bar = LineString([start, end]).buffer(half, cap_style="flat")
            if pattern == "zebra:double":
                bar = bar.difference(line.buffer(min(half / 3, 0.25)))
            strips.append(bar)
    return shapely.union_all(strips).intersection(carriageway), "paint_" + color


def _bench_grade(feature, scenery, terrain, survey):
    surfaces = [scenery.features[i] for i in scenery.index.query(feature.geometry, predicate="intersects")]
    surfaces = [s for s in surfaces if s.kind in {"road", "area", "grove"}
                and s.tags.get("level", "0") == s.tags.get("layer", "0") == "0"
                and s.material != "water"]

    def height(xy):
        ground = terrain.height(xy)
        support = ground.copy()
        for s in surfaces:
            inside = shapely.intersects_xy(s.geometry, *xy.T)
            if not inside.any():
                continue
            if scenery.low_relief_paving:
                top = ground[inside] + _surface_offset(s, True)
            elif s.material == "grass":
                top = ground[inside] + 0.04
            elif s.kind == "road":
                top = ground[inside] + PAVEMENT_OFFSET_M
            else:
                top = survey.ground(*xy[inside].T) + 0.13
            support[inside] = np.maximum(support[inside], top)
        return support
    return height


def _pool_level(feature, survey, offset):
    """Fit one horizontal surface across tiles when direct roof and rim returns agree."""
    if feature.tags.get("leisure") != "swimming_pool" or feature.tags.get("location") != "roof":
        return None
    observations = getattr(survey, "surface_observations", None)
    if observations is None:
        return None
    pool = feature.geometry
    rim = pool.buffer(.9)
    xy, surface = observations(rim.bounds)

    def dominant(mask):
        heights = np.sort(surface[mask & np.isfinite(surface)])
        if len(heights) < 8:
            return None
        ends = np.searchsorted(heights, heights + .22, side="right")
        counts = ends - np.arange(len(heights))
        start = np.argmax(counts)
        if counts[start] >= max(8, .4 * len(heights)):
            return float(np.median(heights[start:ends[start]]))
        return None

    inside = shapely.contains_xy(pool.buffer(-.4), *xy.T)
    level = dominant(inside)
    if level is None:
        return None
    edge = dominant(shapely.contains_xy(rim.difference(pool), *xy.T))
    if edge is None or abs(level - edge) > .22:
        return None
    ground = survey.ground(*xy[inside].T)
    ground = ground[np.isfinite(ground)]
    if len(ground) and level - (np.median(ground) + offset) >= .5:
        return level
    return None


def _service_junction_surface(service, scenery, shape):
    """Give a through street its mapped pavement up to the edge of a joining service road."""
    def ordinary_pavement(f):
        return (f.kind == "road" and f.centerline is not None
                and f.tags.get("layer", "0") == "0"
                and all(f.tags.get(k, "no") == "no" for k in
                        ("tunnel", "bridge", "covered", "traffic_calming", "ford", "area")))

    if not ordinary_pavement(service):
        return shape
    cuts = []
    for coord in (service.centerline.coords[0], service.centerline.coords[-1]):
        endpoint = Point(coord)
        for i in scenery.index.query(endpoint, predicate="intersects"):
            street = scenery.features[i]
            if (street.tags.get("highway") not in {"primary", "secondary", "tertiary", "residential", "unclassified"}
                    or street.material == service.material or not ordinary_pavement(street)):
                continue
            # A coincident mapped vertex is stronger evidence than touching road buffers.
            if coord not in street.centerline.coords:
                continue
            overlap = service.geometry.intersection(street.geometry)
            cuts.extend(p for p in _polygons(overlap) if p.covers(endpoint))
    return shape.difference(unary_union(cuts)) if cuts else shape


def _footway_service_surface(path, scenery, shape):
    """Resolve inferred footway material at shared paved junctions."""
    def eligible(feature):
        tags = feature.tags
        return (feature.kind == "road" and feature.centerline is not None
                and tags.get("level", "0") == tags.get("layer", "0") == "0"
                and all(tags.get(key, "no") == "no" for key in
                        ("bridge", "tunnel", "covered", "indoor", "area", "ford", "traffic_calming"))
                and feature.deck_plane is None
                and feature.id not in scenery.deck_surfaces and feature.id not in scenery.bridge_approaches)

    surface = path.tags.get("surface")
    if not eligible(path) or surface not in (None, "paved") or path.tags.get("footway") == "crossing":
        return shape
    cuts = []
    for coord in (path.centerline.coords[0], path.centerline.coords[-1]):
        endpoint = Point(coord)
        for idx in scenery.index.query(endpoint, predicate="dwithin", distance=1e-6):
            road = scenery.features[idx]
            if road.material == path.material or not eligible(road):
                continue
            highway = road.tags.get("highway")
            if highway == "service":
                # A generic paved tag allows an adjacent paved material at the overlap.
                if surface == "paved":
                    road_surface = road.tags.get("surface")
                    material = road.material if road_surface in (None, "paved") else SURFACE.get(road_surface)
                    if material not in {"asphalt", "concrete", "pavers"}:
                        continue
                if coord not in road.centerline.coords:
                    continue
                pavement = _service_junction_surface(road, scenery, road.geometry)
            elif (surface == "paved" and highway == "footway"
                  and road.tags.get("surface") == "asphalt"
                  and road.tags.get("footway") != "crossing"
                  and coord in (road.centerline.coords[0], road.centerline.coords[-1])):
                pavement = road.geometry
            else:
                continue
            cuts.extend(p for p in _polygons(path.geometry.intersection(pavement)) if p.distance(endpoint) <= 1e-6)
    return shape.difference(unary_union(cuts)) if cuts else shape


def build_scenery(scenery, tile_polygon, survey, terrain_heights=None):
    """Return world-frame (material, mesh) pairs for the exact selected tile."""
    tile = tile_polygon if hasattr(tile_polygon, "bounds") else box(*tile_polygon)
    layers = defaultdict(list)
    material_meshes = defaultdict(list)
    terrain_faces = None
    baskets = []
    basket_base = ()
    for index in sorted(scenery.index.query(tile, predicate="intersects")):
        f = scenery.features[index]
        if f.kind == "waste_basket":
            if tile.distance(f.geometry) <= 1.1:
                baskets.append(f)
            continue
        if f.kind in POINT_PROPS:
            for mat, m in _prop(f, tile, survey):
                material_meshes[mat].append(m)
            continue
        shape = f.geometry.intersection(tile)
        material = "wood-deck" if f.material == "wood" and f.id in scenery.walkable_wood else f.material
        for footprint, deck in scenery.deck_surfaces.get(f.id, ()):
            raised = shape.intersection(footprint)
            if raised.area < 1e-5:
                continue
            plane = np.asarray(deck["plane"])
            center = np.asarray(deck["center"])
            def deck_height(xy):
                return (xy-center) @ plane[:2] + plane[2]
            for poly in _polygons(raised):
                pavement = _draped(poly, survey, .012, fixed_height=deck_height, thickness=.025)
                if pavement is not None:
                    material_meshes[f.material].append(pavement)
            shape = shape.difference(footprint)
        if f.tags.get("highway") == "service":
            shape = _service_junction_surface(f, scenery, shape)
        elif f.tags.get("highway") == "footway":
            shape = _footway_service_surface(f, scenery, shape)
        if shape.area < 1e-5:
            continue
        if f.kind == "marking":
            layers[0.040 if scenery.low_relief_paving else 0.212, f.material, True].append(shape)
            continue
        if f.kind == "road" and any(f.tags.get(key) == "crossing" for key in ("footway", "cycleway", "path")):
            marking = _crossing_paint(f, scenery, tile)
            if marking is not None:
                paint, color = marking
                layers[0.040 if scenery.low_relief_paving else 0.212, color, True].append(paint)
        if f.kind == "steps":
            material_meshes[f.material].extend(_stairs(f, tile, survey, _surface_offset(f, scenery.low_relief_paving)))
            material_meshes["metal"].extend(_stair_rails(f, tile, survey, _surface_offset(f, scenery.low_relief_paving)))
        elif f.kind == "bike_stands":
            material_meshes[f.material].extend(_bike_stands(f, tile, survey))
        elif f.kind == "fence":
            material_meshes[f.material].extend(_fence_rails(f, tile, survey))
        elif f.kind == "bench_way":
            if terrain_faces is None:
                if terrain_heights is None:
                    _, _, terrain_heights = ground_grid(tile.bounds, survey)
                terrain_faces = TerrainFaces(tile.bounds, terrain_heights)
            support_height = _bench_grade(f, scenery, terrain_faces, survey)
            height = _measure(f.tags.get("height"), 0.46)
            wooden = f.material == "wood"
            seat = _draped(shape, survey, height, fixed_height=support_height, thickness=min(0.10, height) if wooden else height)
            if seat is not None:
                material_meshes[f.material].append(seat)
            if wooden:
                # Station the legs on the full mapped line before clipping to a tile.
                count = max(2, int(np.ceil(f.centerline.length / 1.6)) + 1)
                for station in np.linspace(0.15, f.centerline.length - 0.15, count):
                    foot = f.centerline.interpolate(station)
                    pier = foot.buffer(0.065, quad_segs=2).intersection(tile)
                    if pier.area > 1e-5:
                        leg = _draped(pier, survey, height - 0.05, fixed_height=support_height, thickness=height)
                        if leg is not None:
                            material_meshes["metal"].append(leg)
        elif f.kind == "hedge":
            if terrain_faces is None:
                if terrain_heights is None:
                    _, _, terrain_heights = ground_grid(tile.bounds, survey)
                terrain_faces = TerrainFaces(tile.bounds, terrain_heights)
            height = _measure(f.tags.get("height"), 1.2)
            mesh = _draped(shape, survey, height, thickness=height, terrain=terrain_faces)
            if mesh is not None:
                material_meshes[f.material].append(mesh)
        elif f.kind == "wall":
            height = _measure(f.tags.get("height"), 1.2)
            mesh = _draped(shape, survey, height, thickness=height)
            if mesh is not None:
                material_meshes[f.material].append(mesh)
        elif f.kind == "bridge":
            for rail in f.deck_rails:
                material_meshes["metal"].extend(_bridge_rails(rail, tile.bounds))
            m = _bridge(f, shape, survey)
            if m is not None:
                material_meshes[material].append(m)
        else:
            low_relief = scenery.low_relief_paving and f.kind in {"area", "road", "grove"} and f.material != "water"
            offset = _surface_offset(f, low_relief)
            if f.material == "water":
                level = _pool_level(f, survey, offset)
                if level is not None:
                    mesh = _draped(shape, survey, 0, fixed_height=lambda xy: np.full(len(xy), level))
                    if mesh is not None:
                        material_meshes[f.material].append(mesh)
                    continue
            follows_terrain = (
                low_relief
                or f.kind == "road"
                or f.material == "grass"
                or f.tags.get("leisure") == "pitch"
            )
            for endpoint, plane in scenery.bridge_approaches.get(f.id, ()):
                # Only taper the connected way, retaining its original surface outside the join.
                apron = Point(endpoint).buffer(4.0)
                landing = shape.intersection(apron)
                if landing.area < 1e-5:
                    continue
                if terrain_faces is None:
                    if terrain_heights is None:
                        _, _, terrain_heights = ground_grid(tile.bounds, survey)
                    terrain_faces = TerrainFaces(tile.bounds, terrain_heights)
                for poly in _polygons(landing):
                    m = _draped(poly, survey, offset, terrain=terrain_faces)
                    if m is None:
                        continue
                    n = len(m.vertices) // 2
                    xy = m.vertices[:n, [0, 2]]
                    direction = np.array(f.centerline.interpolate(
                        min(4, f.centerline.length), normalized=False).coords[0]) - endpoint
                    if np.linalg.norm(np.asarray(f.centerline.coords[-1])-endpoint) < .01:
                        direction = np.asarray(f.centerline.interpolate(
                            max(0, f.centerline.length-4)).coords[0]) - endpoint
                    direction /= np.linalg.norm(direction)
                    weight = np.clip(1 - ((xy-endpoint) @ direction)/4, 0, 1)
                    # Fade at the circular cut as well so the two pavement meshes join.
                    weight = np.minimum(weight, np.clip(4 - np.linalg.norm(xy-endpoint,axis=1),0,1))
                    delta = weight * (xy @ plane[:2] + plane[2] - m.vertices[:n,1])
                    m.vertices[:,1] += np.tile(delta,2)
                    material_meshes[material].append(m)
                shape = shape.difference(apron)
            if not shape.is_empty:
                layers[offset, material, follows_terrain].append(shape)
    for inferred in _grove_trees(scenery, tile, survey):
        for mat, m in _prop(inferred, tile, survey):
            material_meshes[mat].append(m)
    if baskets:
        from .experiment import mesh_heights

        if terrain_faces is None:
            if terrain_heights is None:
                _, _, terrain_heights = ground_grid(tile.bounds, survey)
            terrain_faces = TerrainFaces(tile.bounds, terrain_heights)
        basket_xy = np.array([f.geometry.coords[0] for f in baskets])
        # A prop crossing a tile edge can sample its supporting triangles from
        # both tiles by using the same point on their shared border.
        for i, feature in enumerate(baskets):
            width = _measure(feature.tags.get("width"), 0.5)
            depth = _measure(feature.tags.get("depth"), width)
            for axis, span in enumerate((width, depth)):
                for edge in (tile.bounds[axis], tile.bounds[axis + 2]):
                    if abs(basket_xy[i, axis] - edge) <= span / 2:
                        basket_xy[i, axis] = edge
        basket_base = terrain_faces.height(basket_xy)
    for (offset, mat, follows_terrain), pieces in sorted(layers.items()):
        if follows_terrain and terrain_faces is None:
            if terrain_heights is None:
                _, _, terrain_heights = ground_grid(tile.bounds, survey)
            terrain_faces = TerrainFaces(tile.bounds, terrain_heights)
        merged = shapely.union_all(pieces, grid_size=1e-6)
        for poly in _polygons(merged):
            mesh = _draped(
                poly, survey, offset, thickness=0.012 if mat.startswith("paint_") else 0.18,
                terrain=terrain_faces if follows_terrain else None
            )
            if mesh is not None:
                material_meshes[mat].append(mesh)
                if baskets and mat != "water":
                    indices = np.flatnonzero(shapely.intersects_xy(poly, *basket_xy.T))
                    if len(indices):
                        top = mesh_heights(mesh, basket_xy[indices])
                        basket_base[indices] = np.fmax(basket_base[indices], top)
    for feature, height in zip(baskets, basket_base):
        for material, mesh in _prop(feature, tile, survey, support_height=height):
            material_meshes[material].append(mesh)
    return [
        (mat, trimesh.util.concatenate(meshes))
        for mat, meshes in sorted(material_meshes.items())
        if meshes
    ]
