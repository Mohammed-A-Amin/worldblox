"""Read public OSM regional snapshots and drape their mapped outdoor features."""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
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


def _surface_candidate(tags):
    return (
        tags.get("type") == "multipolygon"
        and _outdoor(tags)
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


@dataclass
class Scenery:
    features: list
    index: STRtree
    bounds: object


def _way_geometry(refs, coords):
    if len(refs) < 2 or any(n not in coords for n in refs):
        return None
    return LineString([coords[n] for n in refs])


def _buildings_without_overdraw(raw):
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
            tags = {**shells[index][2], **tags}
        results.append((ident, poly, tags))
    for j, (ident, poly, tags) in enumerate(shells):
        geom = poly.difference(unary_union(used[j])) if j in used else poly
        for k, p in enumerate(_polygons(geom)):
            results.append((f"{ident}.{k}" if j in used else ident, p, tags))
    return sorted(results, key=lambda x: x[0])


def load_map(grid, cache_dir):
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
        if kind == "relation" and _surface_candidate(o.get("tags", {}))
    ]
    for r in relations:
        if any(
            ("way", m["ref"]) not in objects for m in r["members"] if m["type"] == "way"
        ):
            for o in _read(f"{API}/relation/{r['id']}/full.json", cache_dir, sources):
                objects.setdefault((o["type"], o["id"]), o)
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
        if not tags or not _outdoor(tags) or line is None:
            continue
        fid = "w" + str(i)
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
            features.append(Feature(fid, kind, material, shape, tags, line))
    for node in nodes:
        tags = node.get("tags", {})
        if not _outdoor(tags):
            continue
        if tags.get("natural") == "tree":
            kind = "tree"
        elif tags.get("amenity") == "bench":
            kind = "bench"
        elif tags.get("highway") == "street_lamp":
            kind = "lamp"
        else:
            continue
        point = Point(coords[node["id"]])
        if not point.buffer(8).intersects(region):
            continue
        features.append(Feature("n" + str(node["id"]), kind, "", point, tags))
    buildings = _buildings_without_overdraw(raw)
    features.sort(key=lambda f: f.id)
    scene = Scenery(
        features,
        STRtree(
            [
                f.geometry.buffer(8)
                if f.kind in ("tree", "bench", "lamp")
                else f.geometry
                for f in features
            ]
        ),
        region,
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
            "scenery_counts": stats,
            "widths": "tagged or estimated by highway class",
            "tree_dimensions": "tagged or inferred from measured surface where available",
            "grove_trees": "inferred crown centers at separated height maxima inside mapped woods",
        },
    )


def _draped(shape, survey, offset, fixed_height=None):
    """Triangulate on a 12 m lattice to follow terrain through polygon interiors."""
    xy_cells = 12.0
    a, b, c, d = shape.bounds
    xs = np.arange(math.floor(a / xy_cells), math.ceil(c / xy_cells)) * xy_cells
    zs = np.arange(math.floor(b / xy_cells), math.ceil(d / xy_cells)) * xy_cells
    if not len(xs) or not len(zs):
        return None
    xs, zs = np.meshgrid(xs, zs)
    cells = shapely.box(
        xs.ravel(), zs.ravel(), xs.ravel() + xy_cells, zs.ravel() + xy_cells
    )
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
    h = survey.ground(xy[:, 0], xy[:, 1]) if fixed_height is None else fixed_height(xy)
    h = np.asarray(h, dtype=float) + offset
    if not np.isfinite(h).all():
        raise ValueError(
            "OSM surface intersects a terrain sample without finite elevation"
        )
    top = np.column_stack([xy[:, 0], h, xy[:, 1]])
    bottom = top.copy()
    bottom[:, 1] -= 0.18
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, start, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    edges = edges[start[counts == 1]]
    l, r = edges.T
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


def _prop(feature, tile, survey):
    x, z = feature.geometry.coords[0]
    ground = float(np.asarray(survey.ground(np.array([x]), np.array([z]))).ravel()[0])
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

    if feature.kind == "tree":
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
        for along in (-0.53, 0.53):
            plank((0.1, 0.43, 0.34), along, 0, 0.215, "metal")
    return meshes


def _bridge(feature, shape, survey):
    line = feature.centerline
    ends = np.array([line.coords[0], line.coords[-1]])
    heights = np.asarray(survey.ground(ends[:, 0], ends[:, 1]))
    if not np.all(np.isfinite(heights)):
        return None

    def interpolate(xy):
        t = shapely.line_locate_point(line, shapely.points(xy), normalized=True)
        return heights[0] + (heights[-1] - heights[0]) * t

    return _draped(shape, survey, 0.38, interpolate)


def _stairs(feature, tile, survey):
    line = feature.centerline
    if line.length < 0.1:
        return []
    width = feature.geometry.area / line.length
    default = max(2, line.length / 0.36)
    steps = int(np.clip(_measure(feature.tags.get("step_count"), default), 1, 160))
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
        m = _draped(tread, survey, 0.20, lambda xy, y=elevation: np.full(len(xy), y))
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


def build_scenery(scenery, tile_polygon, survey):
    """Return world-frame (material, mesh) pairs for the exact selected tile."""
    tile = tile_polygon if hasattr(tile_polygon, "bounds") else box(*tile_polygon)
    layers = defaultdict(list)
    material_meshes = defaultdict(list)
    for index in sorted(scenery.index.query(tile, predicate="intersects")):
        f = scenery.features[index]
        if f.kind in ("tree", "bench", "lamp"):
            for mat, m in _prop(f, tile, survey):
                material_meshes[mat].append(m)
            continue
        shape = f.geometry.intersection(tile)
        if shape.area < 1e-5:
            continue
        if f.kind == "steps":
            material_meshes[f.material].extend(_stairs(f, tile, survey))
        elif f.kind == "bridge":
            m = _bridge(f, shape, survey)
            if m is not None:
                material_meshes[f.material].append(m)
        else:
            offset = (
                0.04
                if f.material == "grass"
                else 0.07
                if f.material == "water"
                else 0.13
                if f.kind == "area"
                else 0.20
            )
            layers[offset, f.material].append(shape)
    for inferred in _grove_trees(scenery, tile, survey):
        for mat, m in _prop(inferred, tile, survey):
            material_meshes[mat].append(m)
    for (offset, mat), pieces in sorted(layers.items()):
        merged = shapely.union_all(pieces, grid_size=1e-6)
        for poly in _polygons(merged):
            mesh = _draped(poly, survey, offset)
            if mesh is not None:
                material_meshes[mat].append(mesh)
    return [
        (mat, trimesh.util.concatenate(meshes))
        for mat, meshes in sorted(material_meshes.items())
        if meshes
    ]
