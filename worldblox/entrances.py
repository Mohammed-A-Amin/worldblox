"""Place exterior door relief only at positively mapped doors on exposed walls."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import shapely
import trimesh
from shapely.geometry import Point, Polygon

from .buildings import _meters, prepare_building
from .terrain import TerrainFaces, ground_grid


@dataclass
class MappedDoor:
    node: int
    origin: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    width: float
    height: float
    tagged_width: bool
    tagged_height: bool
    kind: str
    overhead_roofs: tuple[str, ...] = ()


def _wall_basis(poly, point, span):
    ring = min((poly.exterior, *poly.interiors), key=lambda r: r.distance(point))
    if ring.distance(point) > 0.001:
        return None
    center = np.asarray(point.coords[0])
    station = ring.project(point)
    ends = np.array(
        [
            ring.interpolate((station + sign * span / 2) % ring.length).coords[0]
            for sign in (-1, 1)
        ]
    )
    axis = ends[1] - ends[0]
    length = np.linalg.norm(axis)
    # Doors at corners or on walls too short for the entire opening have ambiguous bearing.
    if length < span - 0.01 or np.linalg.norm(ends.mean(axis=0) - center) > 0.01:
        return None
    axis /= length
    normal = np.array([-axis[1], axis[0]])
    if poly.contains(Point(center + normal * 0.08)):
        normal *= -1
    if not poly.contains(Point(center - normal * 0.08)):
        return None
    return axis, normal


def index_entrances(nodes, coords, buildings, ways, relations, region, *, path_entries=False):
    """Require topological incidence to the source outline, even for split multipolygons."""
    entrances = {
        n["id"]: n["tags"]
        for n in nodes
        if n.get("tags", {}).get("entrance", "no") != "no"
        and region.covers(Point(coords[n["id"]]))
    }
    path_ends = set()
    for way in ways.values() if path_entries else ():
        t = way.get("tags", {})
        if (
            t.get("highway") in {"footway", "path", "pedestrian", "steps"}
            and t.get("area", "no") == "no"
            and all(t.get(k, "no") == "no" for k in ("indoor", "bridge", "tunnel"))
            and t.get("layer", "0") == t.get("level", "0") == "0"
            and len(way.get("nodes", ())) >= 2
        ):
            path_ends.update((way["nodes"][0], way["nodes"][-1]))
    owners = defaultdict(set)
    relations = {r["id"]: r for r in relations}
    polygons = [p for _, p, _ in buildings]
    spatial = shapely.STRtree(polygons)
    overhead_clearance = [
        (_meters(tags.get("min_height")) or 0)
        if "roof" in (tags.get("building"), tags.get("building:part")) else 0
        for _, _, tags in buildings
    ]
    for i, (fid, poly, _) in enumerate(buildings):
        source = fid.split(":")[0].split(".")[0]
        osm_id = int(source[1:])
        if source.startswith("r"):
            members = [
                m["ref"]
                for m in relations[osm_id]["members"]
                if m["type"] == "way" and m.get("role", "") in ("", "outer", "inner")
            ]
        else:
            members = [osm_id]
        for wid in members:
            for nid in entrances.keys() & ways.get(wid, {}).get("nodes", []):
                if poly.boundary.distance(Point(coords[nid])) <= 0.001:
                    owners[nid].add(i)

    by_building = defaultdict(list)
    counts = Counter(mapped=len(entrances), incident_to_resolved_footprints=len(owners))
    for nid, indices in sorted(owners.items()):
        tags = entrances[nid]
        kind = tags.get("door")
        if kind == "unspecified":
            continue
        if kind is None and nid in path_ends:
            kind = "unspecified"
        if (
            kind not in ("yes", "hinged", "double", "swinging", "unspecified")
            or tags.get("barrier", "no") != "no"
            or tags["entrance"]
            not in ("yes", "main", "secondary", "home", "exit", "service", "emergency")
            or tags.get("level", "0") != "0"
            or tags.get("layer", "0") != "0"
        ):
            continue
        width, height = (_meters(tags.get(k)) for k in ("width", "height"))
        if (
            "width" in tags
            and (width is None or not 0.45 <= width <= 4)
            or "height" in tags
            and (height is None or not 1.4 <= height <= 4)
        ):
            continue
        span = width if width is not None else 1.8 if kind == "double" else 0.95
        door_height = height if height is not None else 2.1
        center = np.array(coords[nid])
        placements = []
        for i in sorted(indices):
            fid, poly, building = buildings[i]
            if (
                building.get("building") in ("roof", "bridge", "carport")
                or building.get("building:part") in ("roof", "bridge", "carport")
                or building.get("bridge", "no") != "no"
                or building.get("layer", "0") != "0"
                or building.get("level", "0") != "0"
                or (_meters(building.get("min_height")) or 0) > 0
                or (_meters(building.get("building:min_level")) or 0) > 0
            ):
                continue
            basis = _wall_basis(poly, Point(center), span + 0.16)
            if basis is None:
                continue
            axis, normal = basis
            # The whole relief must fit on the original exterior, inside the selected grid.
            strip = Polygon(
                [
                    center + axis * a * (span / 2 + 0.08) + normal * b
                    for a, b in ((-1, 0), (1, 0), (1, 0.16), (-1, 0.16))
                ]
            )
            overlaps = [j for j in spatial.query(strip)
                        if j != i and polygons[j].intersection(strip).area > 1e-5]
            if (not region.covers(strip) or poly.intersection(strip).area > 0.002
                    or any(overhead_clearance[j] < door_height + 0.10 for j in overlaps)):
                continue
            placements.append(
                (
                    fid,
                    MappedDoor(
                        nid,
                        center,
                        axis,
                        normal,
                        span,
                        door_height,
                        width is not None,
                        height is not None,
                        kind,
                        tuple(sorted(buildings[j][0] for j in overlaps)),
                    ),
                )
            )
        if len(placements) == 1:
            fid, door = placements[0]
            by_building[fid].append(door)
    # Different source IDs may describe the same doorway. Leave overlapping openings
    # unresolved when their projected geometry would overlap.
    for fid, doors in list(by_building.items()):
        conflicts = set()
        for i, d in enumerate(doors):
            for other in doors[i + 1 :]:
                delta = other.origin - d.origin
                if (
                    d.normal @ other.normal > 0.99
                    and abs(delta @ d.normal) < 0.05
                    and abs(delta @ d.axis) < (d.width + other.width) / 2 + 0.14
                ):
                    conflicts.update((d.node, other.node))
        by_building[fid] = [d for d in doors if d.node not in conflicts]
    counts["eligible_for_grade_placement"] = sum(map(len, by_building.values()))
    return by_building, dict(counts)


def _door_solids(d, grade):
    solids = []
    transform = np.eye(4)
    transform[[0, 2], 0] = d.axis
    transform[[0, 2], 2] = d.normal
    transform[:3, 3] = [d.origin[0], grade, d.origin[1]]

    def panel(x, y, z, width, height, depth, color):
        mesh = trimesh.creation.box(extents=[width, height, depth])
        mesh.apply_translation([x, y, z])
        mesh.apply_transform(transform)
        mesh.visual.vertex_colors = [*color, 255]
        solids.append(mesh)

    frame_color, leaf_color = (100, 94, 83), (79, 80, 75)
    for sign in (-1, 1):
        panel(
            sign * (d.width / 2 + 0.035),
            d.height / 2,
            0.08,
            0.07,
            d.height,
            0.16,
            frame_color,
        )
    panel(0, d.height + 0.035, 0.08, d.width + 0.14, 0.07, 0.16, frame_color)
    leaves = 2 if d.kind == "double" else 1
    for i in range(leaves):
        panel(
            (i + 0.5 - leaves / 2) * d.width / leaves,
            d.height / 2,
            0.035,
            d.width / leaves - 0.01,
            d.height - 0.01,
            0.05,
            leaf_color,
        )
    return solids


def entrance_grades(grid, survey, entrances, *, fit_ground=False, grid_for_tile=None):
    """Place the sill on the actual terrain face, including across ownership boundaries."""
    tile_points = defaultdict(list)
    for doors in entrances.values():
        for door in doors:
            point = door.origin + 0.08 * door.normal
            col, row = (point // grid.tile_size).astype(int)
            tile_points[min(row, grid.rows - 1), min(col, grid.cols - 1)].append(
                (door.node, point)
            )
    grades = {}
    for tile in grid.tiles():
        if points := tile_points.get((tile.row, tile.col)):
            ids, xy = zip(*points)
            _, _, heights = (
                grid_for_tile(tile)
                if grid_for_tile is not None
                else ground_grid(tile.bounds, survey, fit_ground=fit_ground)
            )
            faces = TerrainFaces(tile.bounds, heights)
            grades.update(zip(ids, faces.height(np.asarray(xy))))
    return grades


def check_overhead_grades(entrances, grades, buildings, grid, survey):
    """Compare absolute roof underside with the fitted approach grade on sloping ground."""
    needed = {roof for doors in entrances.values() for door in doors for roof in door.overhead_roofs}
    if not needed:
        return
    bottoms = {fid: prepare_building(poly, tags, survey).bottom for fid, poly, tags in buildings
               if fid in needed and grid.polygon.covers(poly)}
    for doors in entrances.values():
        for door in doors:
            if any(bottoms.get(fid, -np.inf) < grades[door.node] + door.height + 0.10
                   for fid in door.overhead_roofs):
                grades[door.node] = np.nan


def render_entrances(doors, polygon, grades, shell):
    """Closed solids on the shell preserve its topology and do not open an interior."""
    solids, observations = [], []
    for d in doors:
        if (
            d.kind == "unspecified"
            or polygon.boundary.distance(Point(d.origin)) > 0.001
        ):
            continue
        offsets = np.array([-d.width / 2 - 0.06, 0, d.width / 2 + 0.06])
        inside = d.origin + offsets[:, None] * d.axis - 0.08 * d.normal
        if not all(polygon.contains(Point(p)) for p in inside):
            continue
        grade = float(grades[d.node])
        ceiling = shell.bounds[1, 1] + 1
        origins = np.column_stack((inside[:, 0], np.full(3, ceiling), inside[:, 1]))
        hits, rays, _ = shell.ray.intersects_location(
            origins, [[0, -1, 0]] * 3, multiple_hits=False
        )
        if (
            not np.isfinite(grade)
            or len(set(rays)) != 3
            or hits[:, 1].min() < grade + d.height + 0.08
        ):
            continue
        solids.extend(_door_solids(d, grade))
        observations.append(
            {
                "osm_node": d.node,
                "door_tag": d.kind,
                "east_south_m": d.origin.tolist(),
                "threshold_elevation_m": grade,
                "width_m": d.width,
                "height_m": d.height,
                "width_source": "OSM" if d.tagged_width else "estimated",
                "height_source": "OSM" if d.tagged_height else "estimated",
            }
        )
    return (trimesh.util.concatenate(solids) if solids else None), observations


def recess_access_points(doors, polygon, grades, shell):
    """Make sealed entrance recesses at outdoor path endpoints with an unspecified door."""
    pockets, records = [], []
    for d in doors:
        if (
            d.kind != "unspecified"
            or polygon.boundary.distance(Point(d.origin)) > 0.001
        ):
            continue
        depth = 0.16
        grade = float(grades[d.node])
        if not np.isfinite(grade) or grade < shell.bounds[0, 1]:
            continue
        # Keep the entire rear wall inside the building, including at thin wings.
        rear = d.origin - depth * d.normal
        corners = rear + np.array([[-0.5], [0], [0.5]]) * d.width * d.axis
        footprint = Polygon(
            [
                corners[0],
                corners[2],
                corners[2] + (0.001 + depth) * d.normal,
                corners[0] + (0.001 + depth) * d.normal,
            ]
        )
        if footprint.intersection(polygon).area < depth * d.width - 0.001:
            continue
        rays = np.column_stack(
            (corners[:, 0], np.full(3, shell.bounds[1, 1] + 1), corners[:, 1])
        )
        hits, ids, _ = shell.ray.intersects_location(
            rays, [[0, -1, 0]] * 3, multiple_hits=False
        )
        if len(set(ids)) != 3 or hits[:, 1].min() < grade + d.height + 0.1:
            continue
        pose = np.eye(4)
        pose[[0, 2], 0] = d.axis
        pose[[0, 2], 2] = d.normal
        mid = d.origin + (0.04 - depth) / 2 * d.normal
        pose[:3, 3] = [mid[0], grade + d.height / 2, mid[1]]
        cutter = trimesh.creation.box([d.width, d.height, depth + 0.04], transform=pose)
        if cutter.volume < 0:
            cutter.invert()
        pockets.append(cutter)
        records.append(
            {
                "osm_node": d.node,
                "east_south_m": d.origin.tolist(),
                "normal_east_south": d.normal.tolist(),
                "threshold_elevation_m": grade,
                "width_m": d.width,
                "height_m": d.height,
                "width_source": "OSM" if d.tagged_width else "estimated",
                "height_source": "OSM" if d.tagged_height else "estimated",
                "estimated_depth_m": depth,
                "evidence": "entrance on footprint and endpoint of outdoor pedestrian way",
            }
        )
    if not pockets or not shell.is_volume:
        return shell, []
    carved = trimesh.boolean.difference([shell, *pockets], engine="manifold")
    if not carved.is_volume or len(carved.faces) > 20000:
        return shell, []
    # Use original face colors for the outer surface and a neutral dark finish inside the pockets.
    _, dist, face = shell.nearest.on_surface(carved.triangles_center)
    colors = shell.visual.face_colors[face].copy()
    colors[dist > 0.002] = [85, 83, 77, 255]
    carved.visual.face_colors = colors
    # The upward-facing sill sits inside the opening, below the aerial camera's view.
    carved.face_attributes["aerial_roof"] = (
        (carved.face_normals[:, 1] > 1e-8)
        & (dist <= 0.002)
        & (shell.face_normals[face, 1] > 1e-8)
    )
    return carved, records
