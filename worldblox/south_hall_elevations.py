"""Build South Hall's observed architectural vocabulary in the regional metric frame."""

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon, box

from .facades import _registry

DATA = Path(__file__).parent / "data/facades/south-hall-elevations.json"
STONE = (105, 111, 108)
IRON = (152, 143, 125)
LIGHT_TRIM = (188, 178, 154)
SHADE = (115, 104, 90)
WOOD = (83, 78, 69)
GLASS = (60, 79, 88)


@dataclass
class Wall:
    face: str
    start: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    length: float
    station_start: float
    station_end: float

    def local(self, station):
        return (
            (station - self.station_start)
            * self.length
            / (self.station_end - self.station_start)
        )

    def world(self, local_x):
        return self.start + np.asarray(local_x)[..., None] * self.tangent


def _walls(poly, origin, north, east):
    ring = np.asarray(poly.exterior.coords)[:, :2]
    result = []
    for a, b in pairwise(ring):
        delta = b - a
        length = np.linalg.norm(delta)
        if length < 0.01:
            continue
        middle = (a + b) / 2 - origin
        along_north = abs(delta @ north) > abs(delta @ east)
        measure = north if along_north else east
        if along_north:
            face = "east" if middle @ east > -5 else "west"
            outward = east if face == "east" else -east
        else:
            face = (
                "north"
                if middle @ north > 20
                else "south"
                if middle @ north < -20
                else "return"
            )
            outward = north if face == "north" else -north
            if face == "return":
                outward = north if middle @ north > 0 else -north
        if delta @ measure < 0:
            a, b = b, a
        tangent = (b - a) / length
        normal = np.array([-tangent[1], tangent[0]])
        if normal @ outward < 0:
            normal *= -1
        result.append(
            Wall(
                face,
                a,
                tangent,
                normal,
                length,
                (a - origin) @ measure,
                (b - origin) @ measure,
            )
        )
    return result


@lru_cache(maxsize=512)
def _profile_mesh(wkb):
    """Triangulate a local profile once, preserving inner rings and hard material edges."""
    poly = shapely.from_wkb(wkb)
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    coords = np.array([p.exterior.coords[:3] for p in tri], dtype=float)
    xy, faces = np.unique(coords.reshape(-1, 2), axis=0, return_inverse=True)
    return trimesh.creation.extrude_triangulation(xy, faces.reshape(-1, 3), 1)


def _join(material, batch, vertices, triangles, colors):
    mesh = trimesh.Trimesh(
        vertices=np.vstack(vertices), faces=np.vstack(triangles), process=False
    )
    mesh.visual.face_colors = np.vstack(colors)
    mesh = trimesh.graph.smooth_shade(mesh, angle=np.deg2rad(25), facet_minarea=None)
    return f"elevations_{material}_{batch}", mesh


class Parts:
    def __init__(self, grade):
        self.grade = grade
        self.arrays = defaultdict(list)

    def add(self, mat, wall, profile, x, height, near, far, rgb):
        for part in shapely.get_parts(profile):
            if part.geom_type != "Polygon" or part.area < 1e-6:
                continue
            mesh = _profile_mesh(part.wkb)
            v = np.asarray(mesh.vertices)
            horizontal = (
                wall.world(v[:, 0] + x)
                + (near + v[:, 2:3] * (far - near)) * wall.normal
            )
            world = np.column_stack(
                (horizontal[:, 0], self.grade + height + v[:, 1], horizontal[:, 1])
            )
            # Changing the wall direction can reflect the local coordinate frame.
            faces = (
                mesh.faces
                if wall.tangent[0] * wall.normal[1] - wall.tangent[1] * wall.normal[0]
                > 0
                else mesh.faces[:, ::-1]
            )
            self.arrays[mat].append((world, faces, rgb))

    def block(self, mat, wall, x1, x2, lo, hi, near, far, rgb):
        if x2 <= x1 or hi <= lo:
            return
        # Rounded dimensions preserve cache sharing across repeated moldings.
        self.add(
            mat,
            wall,
            box(0, 0, round(x2 - x1, 5), round(hi - lo, 5)),
            x1,
            lo,
            near,
            far,
            rgb,
        )

    def meshes(self):
        out = []
        for mat, solids in self.arrays.items():
            vs, fs, cs, count, faces_count, batch = [], [], [], 0, 0, 0

            for verts, faces, color in solids:
                if faces_count + len(faces) > 15000 and vs:
                    out.append(_join(mat, batch, vs, fs, cs))
                    vs, fs, cs, count, faces_count = [], [], [], 0, 0
                    batch += 1
                vs.append(verts)
                fs.append(faces + count)
                cs.append(np.tile([*color, 255], (len(faces), 1)))
                count += len(verts)
                faces_count += len(faces)
            if vs:
                out.append(_join(mat, batch, vs, fs, cs))
        return out


@lru_cache(maxsize=48)
def _opening(width, height, rise):
    """A round-headed or segmental arch over two straight jambs."""
    angle = np.linspace(0, np.pi, 17)
    arc = zip(width / 2 * np.cos(angle), height - rise + rise * np.sin(angle))
    return Polygon([(-width / 2, 0), (width / 2, 0), *arc])


def _ring(shape, thickness):
    return shape.buffer(thickness, join_style="mitre").difference(shape)


def _window(parts, wall, x, y, width, height, kind):
    end = wall.face in {"north", "south"}
    rise = width * 0.49 if kind == "upper" else 0.18 if kind == "lower" else 0.09
    aperture = _opening(width, height, rise)
    # A closed liner connects the recessed glazing to the face of the wall cut.
    p = lambda mat, shape, back, front, col: parts.add(
        mat, wall, shape, x, y, back, front, col
    )
    p("window_reveals", _ring(aperture, 0.075), -0.17, 0.055, SHADE)
    p("glazing", aperture, -0.13, -0.10, GLASS)
    p("window_sash", _ring(aperture.buffer(-0.055), 0.055), -0.101, -0.06, WOOD)
    bar = box(-0.023, 0.025, 0.023, height - 0.025)
    for level in (0.32, 0.58, 0.78) if kind != "base" else (0.52,):
        yy = height * level
        bar = bar.union(box(-width / 2, yy - 0.023, width / 2, yy + 0.023))
    p("window_sash", aperture.intersection(bar), -0.098, -0.048, WOOD)
    p("cast_iron", _ring(aperture, 0.115), -0.006, 0.11, IRON)
    if kind != "base":
        # Hood and keystone form a projecting edge above the arched opening.
        hood = _ring(aperture.buffer(0.115, join_style="mitre"), 0.085).intersection(
            box(-width, height - rise - 0.10, width, height + 0.25)
        )
        p("window_hoods", hood, 0.045, 0.2, LIGHT_TRIM)
        p(
            "window_hoods",
            Polygon(
                [
                    (-0.07, height - 0.012),
                    (0.07, height - 0.012),
                    (0.115, height + 0.22),
                    (-0.115, height + 0.22),
                ]
            ),
            0.07,
            0.23,
            IRON,
        )
        p(
            "spandrel",
            box(-width * 0.52, -0.51, width * 0.52, -0.10),
            0.012,
            0.105,
            IRON,
        )
        p(
            "spandrel",
            _ring(box(-width * 0.41, -0.43, width * 0.41, -0.19), 0.040),
            0.104,
            0.15,
            LIGHT_TRIM,
        )
        if end and kind == "upper":
            # Archival imagery shows shallow ornamental rectangles under the end cornice. The floral motif is unresolved.
            panel = box(-width * 0.53, height + 0.34, width * 0.53, height + 0.81)
            p("end_panels", _ring(panel, 0.06), 0.018, 0.115, IRON)
    parts.block(
        "sills",
        wall,
        x - width / 2 - 0.16,
        x + width / 2 + 0.16,
        y - 0.085,
        y + 0.015,
        0.008,
        0.22,
        LIGHT_TRIM,
    )
    return aperture


def _record(wall, x, y, profile, grade, source, role):
    coords = np.asarray(profile.exterior.coords)[:-1]
    xy = wall.world(coords[:, 0] + x)
    lo, _, hi, top = profile.bounds
    return {
        "face": wall.face,
        "kind": role,
        "evidence": source,
        "width_m": hi - lo,
        "center_east_south_m": wall.world(x).round(5).tolist(),
        "sill_navd88_m": round(grade + y, 5),
        "head_navd88_m": round(grade + y + top, 5),
        "outline_xyz_m": np.column_stack((xy[:, 0], grade + y + coords[:, 1], xy[:, 1]))
        .round(5)
        .tolist(),
    }


def _facade_piers(parts, wall, station):
    x = wall.local(station)
    # Sanctioned by the period descriptions. The flutes and capitals use estimated profiles.
    for lo, hi in ((3.48, 8.52), (8.89, 14.06)):
        parts.block("pilasters", wall, x - 0.25, x + 0.25, lo, hi, -0.01, 0.11, IRON)
        for d in (-0.167, -0.082, 0.0, 0.082, 0.167):
            parts.block(
                "pilaster_flutes",
                wall,
                x + d - 0.018,
                x + d + 0.018,
                lo + 0.2,
                hi - 0.23,
                0.10,
                0.147,
                LIGHT_TRIM,
            )
        for a, b, width, depth in (
            (lo, lo + 0.16, 0.31, 0.185),
            (hi - 0.22, hi - 0.13, 0.30, 0.185),
            (hi - 0.13, hi, 0.35, 0.24),
        ):
            parts.block(
                "capitals", wall, x - width, x + width, a, b, 0.012, depth, LIGHT_TRIM
            )


def _perimeter_courses(polygon, grade):
    """Sweep each stepped molding around the closed footprint, sharing its corner edges."""
    perimeter = np.asarray(shapely.orient_polygons(polygon).exterior.coords)[:-1]
    edge = np.roll(perimeter, -1, axis=0) - perimeter
    edge /= np.linalg.norm(edge, axis=1, keepdims=True)
    outward = np.column_stack((edge[:, 1], -edge[:, 0]))
    preceding = np.roll(outward, 1, axis=0)
    # Miter direction has unit projection on both adjacent edge normals.
    miter = (outward + preceding) / (
        1.0 + np.sum(outward * preceding, axis=1, keepdims=True)
    )
    count = len(perimeter)
    stacks = [
        ((3.05, 3.20, 0.17, IRON), (3.20, 3.36, 0.21, LIGHT_TRIM)),
        ((8.43, 8.57, 0.15, SHADE), (8.57, 8.72, 0.24, LIGHT_TRIM)),
        ((14.02, 14.17, 0.21, IRON),),
        ((14.37, 14.53, 0.37, IRON), (14.53, 14.67, 0.49, LIGHT_TRIM)),
    ]
    solids = []
    idx = np.arange(count)
    other = np.roll(idx, -1)
    for tiers in stacks:
        profile = [(-0.025, tiers[0][0], tiers[0][3])]
        for bottom, top, depth, color in tiers:
            profile.extend(((depth, bottom, color), (depth, top, color)))
        profile.append((-0.025, tiers[-1][1], tiers[-1][3]))
        vertices, faces, colors = [], [], []
        for k, (depth, y, color) in enumerate(profile):
            xy = perimeter + depth * miter
            vertices.append(
                np.column_stack((xy[:, 0], np.full(count, grade + y), xy[:, 1]))
            )
            first = k * count
            second = ((k + 1) % len(profile)) * count
            faces.extend(
                (
                    np.column_stack((first + idx, first + other, second + other)),
                    np.column_stack((first + idx, second + other, second + idx)),
                )
            )
            colors.append(np.tile([*color, 255], (2 * count, 1)))
        solid = trimesh.Trimesh(np.vstack(vertices), np.vstack(faces), process=False)
        if solid.volume < 0:
            solid.invert()
        solid.visual.face_colors = np.vstack(colors)
        solids.append(solid)
    return trimesh.graph.smooth_shade(
        trimesh.util.concatenate(solids), angle=np.deg2rad(25), facet_minarea=None
    )


def _cornice_brackets(parts, wall):
    # Even rhythm backed by the cornice profile in every inspected elevation.
    indent = 0.34
    for x in np.arange(indent, wall.length - 0.12, 0.69):
        parts.block(
            "cornice_brackets",
            wall,
            x - 0.075,
            x + 0.075,
            14.16,
            14.37,
            0.04,
            0.29,
            IRON,
        )
        parts.block(
            "cornice_brackets",
            wall,
            x - 0.100,
            x + 0.100,
            14.30,
            14.39,
            0.08,
            0.35,
            LIGHT_TRIM,
        )


def _plinth(parts, wall, holes):
    void = shapely.union_all(holes) if holes else None
    for row, y in enumerate(np.arange(-1.76, 3.04, 0.4)):
        for col, x in enumerate(np.arange(-0.64 * (row % 2), wall.length, 1.28)):
            x1, x2 = max(0, x + 0.012), min(wall.length, x + 1.27)
            if x2 - x1 < 0.03:
                continue
            hi = min(y + 0.385, 3.065)
            shape = box(x1, y, x2, hi)
            shade = -5 + (row * 3 + col * 7) % 11
            rgb = tuple(c + shade for c in STONE)
            if void is not None and shape.intersects(void):
                parts.add(
                    "base_stone", wall, shape.difference(void), 0, 0, -0.012, 0.092, rgb
                )
            else:
                parts.block("base_stone", wall, x1, x2, y, hi, -0.012, 0.092, rgb)


def build_elevations(grid, polygon, grade_m):
    """Return named meshes and their evidence. Call for the complete South Hall footprint."""
    data = json.loads(DATA.read_text())
    measured = _registry()[data["feature"]]
    origin = np.array(grid.project(*measured["axis_origin_lonlat"]))
    north = np.array(grid.project(*measured["axis_positive_lonlat"])) - origin
    north /= np.linalg.norm(north)
    east = np.array([-north[1], north[0]])
    walls = _walls(polygon, origin, north, east)
    parts = Parts(float(grade_m))
    openings = []
    sources_by_wall = {
        "east": "Same-session CC0 2013 facade photographs; wing and basement stations estimated by rhythm.",
        "west": "Bay count and grouping from circa-1885 west elevation, NISEE retrofit record of preserved openings. Metric placement estimated.",
        "north": "Five bays visible in NISEE CR0346. Regularized spacing, obscured basement and sash subdivisions inferred.",
        "south": "Outer bays visible in NISEE CR0347/0348. Five-bay layout inferred from the paired end, with current occlusion and survey uncertainty.",
    }

    def locate(face, station):
        candidates = [
            s
            for s in walls
            if s.face == face
            and s.station_start - 1e-6 <= station <= s.station_end + 1e-6
        ]
        if not candidates:
            raise ValueError(
                f"{face} station {station:.2f} outside South Hall footprint"
            )
        return candidates[0]

    def add_window(face, station, kind):
        wall = locate(face, station)
        sill, width, height = {
            "upper": (9.57, 1.36, 3.52),
            "lower": (3.77, 1.38, 3.77),
            "base": (0.18, 1.03, 2.48),
        }[kind]
        if face in {"north", "south"}:
            width = {"upper": 1.22, "lower": 1.25, "base": 0.95}[kind]
        if face == "east" and kind != "base":
            for discovered in measured["openings"]:
                bounds = Polygon(discovered["profile_m"]).bounds
                if (
                    abs((bounds[0] + bounds[2]) / 2 - station) < 0.62
                    and abs(bounds[1] - sill) < 1.2
                ):
                    return
        x = wall.local(station)
        profile = _window(parts, wall, x, sill, width, height, kind)
        openings.append(
            _record(wall, x, sill, profile, grade_m, sources_by_wall[face], kind)
        )

    wings = data["wing_stations_from_east_entrance_m"]
    for face in ("east", "west"):
        for kind in ("lower", "upper"):
            for station in [*wings, *data[f"{face}_central_{kind}_stations_m"]]:
                add_window(face, station, kind)
        for station in (
            data["east_basement_regular_stations_m"]
            if face == "east"
            else [*wings, *data["west_central_lower_stations_m"]]
        ):
            add_window(face, station, "base")

    for face in ("north", "south"):
        end_walls = [s for s in walls if s.face == face]
        a = min(s.station_start for s in end_walls)
        b = max(s.station_end for s in end_walls)
        for fraction in data["end_bay_fractions_west_to_east"]:
            for kind in ("base", "lower", "upper"):
                add_window(face, a + (b - a) * fraction, kind)
        for frac in (0.233, 0.413, 0.587, 0.767):
            station = a + (b - a) * frac
            wall = locate(face, station)
            x = wall.local(station)
            # Four projecting chimney breasts, conspicuous in CR0346, have shallow masonry relief.
            for lo, hi in ((3.36, 8.43), (8.72, 14.02)):
                parts.block(
                    "brick_breasts",
                    wall,
                    x - 0.44,
                    x + 0.44,
                    lo,
                    hi,
                    -0.012,
                    0.23,
                    (132, 81, 71),
                )
                parts.block(
                    "breast_coping",
                    wall,
                    x - 0.48,
                    x + 0.48,
                    hi - 0.08,
                    hi,
                    0.018,
                    0.28,
                    IRON,
                )

    for face in ("west", "east"):
        for station in (-17.0, 18.0):
            wall = locate(face, station)
            x = wall.local(station)
            for lo, hi in ((3.36, 8.43), (8.72, 14.02)):
                parts.block(
                    "brick_breasts",
                    wall,
                    x - 1.0,
                    x + 1.0,
                    lo,
                    hi,
                    -0.015,
                    0.27,
                    (132, 81, 71),
                )
                parts.block(
                    "breast_coping",
                    wall,
                    x - 1.04,
                    x + 1.04,
                    hi - 0.095,
                    hi,
                    0.018,
                    0.31,
                    IRON,
                )
        piers = [-22.03, -12.22, 13.24, 22.92]
        if face == "west":
            # The archived west elevation separates the three upper triplets with two additional pilasters.
            piers.extend((-3.64, 5.02))
        for station in piers:
            _facade_piers(parts, locate(face, station), station)

    wpos = np.array(grid.project(*data["west_entrance_lonlat"]))
    sta = (wpos - origin) @ north
    wall = locate("west", sta)
    x = wall.local(sta)
    door_y = -0.26
    door = box(-0.78, 0, 0.78, 2.48)
    parts.add("west_door_leaf", wall, door, x, door_y, -0.145, -0.115, (87, 64, 51))
    parts.add("west_door_liner", wall, _ring(door, 0.13), x, door_y, -0.17, 0.138, IRON)
    for dx in (-0.35, 0.35):
        parts.block(
            "west_transom",
            wall,
            x + dx - 0.23,
            x + dx + 0.23,
            door_y + 1.02,
            door_y + 2.02,
            -0.114,
            -0.097,
            GLASS,
        )
    parts.block(
        "west_door_joinery",
        wall,
        x - 0.021,
        x + 0.021,
        door_y + 0.016,
        door_y + 2.44,
        -0.114,
        -0.075,
        WOOD,
    )
    parts.block(
        "west_door_joinery",
        wall,
        x - 0.88,
        x + 0.88,
        door_y + 2.49,
        door_y + 2.66,
        -0.02,
        0.19,
        LIGHT_TRIM,
    )
    openings.append(
        _record(
            wall,
            x,
            door_y,
            door,
            grade_m,
            "Mapped hinged west entrance on level 0 (OSM 12632518269). Width, paint, height and leaf details inferred; historical west stairs removed.",
            "door",
        )
    )
    for wall in walls:
        _cornice_brackets(parts, wall)
        holes = []
        for opening in openings:
            if opening["face"] != wall.face or opening["sill_navd88_m"] - grade_m > 3.1:
                continue
            coords = np.asarray(opening["outline_xyz_m"])
            relative = coords[:, [0, 2]] - wall.start
            if np.max(np.abs(relative @ wall.normal)) > 0.20:
                continue
            holes.append(
                Polygon(
                    np.column_stack((relative @ wall.tangent, coords[:, 1] - grade_m))
                )
            )
        _plinth(parts, wall, holes)
    pieces = parts.meshes()
    pieces.append(("elevations_courses_0", _perimeter_courses(polygon, grade_m)))
    return pieces, {
        "openings": openings,
        "sources": data["sources"],
        "limitations": data["limitations"],
        "repeated_end_panel": "The source identifies decorative iron fruit-and-grain reliefs. The mesh represents their raised panel frames.",
    }
