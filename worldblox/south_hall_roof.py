"""Build South Hall's measured three-part roof in the regional metric frame.

The observations come from 2021 LiDAR sections, two registered 2013 east views
and the archived west elevation. Independent flight samples are only used by
the benchmark after export. Coordinates in this file are station north along
the building, height NAVD88, and outward distance toward its east facade.
"""

from collections import defaultdict
from functools import lru_cache
from math import ceil, pi

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

# Surveyed frame anchored at the 2021 crop centroid and registered facade axis.
CENTER = (-122.25853636677641, 37.871340493952914)
AXIS = ((-122.2584424, 37.8713574), (-122.2585155, 37.8715582))
EAVE_M = 107.20

# (station min/max, depth min/max, elevation). The steep lower slopes and
# shallower upper hips have distinct knees, visible in the raw return sections.
# The west soffits cover the offset between mapped masonry and observed eaves.
ROOF_BANDS = {
    "center": [
        (-13.65, 12.20, -9.20, 9.73, 107.10),
        (-13.65, 12.20, -9.20, 9.73, 107.23),
        (-13.45, 12.08, -8.00, 9.10, 107.36),
        (-12.87, 11.59, -7.00, 8.27, 110.77),
        (-12.39, 11.13, -6.65, 7.95, 110.80),
        (-5.62, 4.72, 0.59, 0.78, 113.18),
    ],
    "south": [
        (-24.24, -12.52, -7.98, 10.60, 107.08),
        (-24.24, -12.52, -7.98, 10.60, 107.22),
        (-23.40, -12.54, -6.55, 9.66, 107.34),
        (-21.03, -14.62, -4.24, 7.35, 110.03),
        (-19.69, -16.08, -1.40, 5.20, 110.33),
        (-18.20, -17.65, 0.80, 2.40, 111.10),
    ],
    "north": [
        (11.51, 23.23, -7.99, 10.42, 107.10),
        (11.51, 23.23, -7.99, 10.42, 107.24),
        (11.52, 22.34, -6.83, 9.43, 107.36),
        (13.90, 20.18, -4.48, 7.05, 110.02),
        (15.45, 18.57, -1.59, 5.08, 110.35),
        (16.73, 17.19, 0.62, 2.49, 111.16),
    ],
}

MATERIALS = {
    "slate": ((67, 71, 78), 0.86, 0.02),
    "copper": ((154, 114, 85), 0.65, 0.25),
    "wood": ((180, 158, 126), 0.79, 0.01),
    "stone": ((165, 159, 148), 0.83, 0.00),
    "brick": ((134, 87, 77), 0.91, 0.00),
    "iron": ((73, 67, 62), 0.59, 0.45),
    "glass": ((54, 68, 82), 0.32, 0.23),
}


def _band_mesh(rings):
    """Connect rectangular level curves into a single closed, faceted solid."""
    verts = []
    for left, right, back, front, height in rings:
        verts.extend(
            [
                (left, height, back),
                (left, height, front),
                (right, height, front),
                (right, height, back),
            ]
        )
    faces = [(2, 1, 0), (3, 2, 0)]
    for base in range(0, len(verts) - 4, 4):
        for i in range(4):
            a, b = base + i, base + (i + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    q = len(verts) - 4
    faces.extend([(q, q + 1, q + 2), (q, q + 2, q + 3)])
    return trimesh.Trimesh(verts, faces, process=False)


def _box(center, size):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(center)
    return mesh


def _profile(poly, direction, center, start, end):
    """Extrude a planar facade cross-section outward from its own local origin."""
    tangent = np.array([direction[1], -direction[0]])
    transform = np.array(
        [
            [tangent[0], 0, direction[0], center[0] + start * direction[0]],
            [0, 1, 0, center[1]],
            [tangent[1], 0, direction[1], center[2] + start * direction[1]],
            [0, 0, 0, 1],
        ]
    )
    mesh = trimesh.creation.extrude_polygon(poly, end - start, engine="earcut")
    if (mesh.area_faces < 1e-12).any():
        # Clipping an arched moulding can leave collinear contour vertices. Keep
        # the exact contour and retriangulate the cap before computing normals.
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        xy = np.array([t.exterior.coords[:3] for t in tris]).reshape(-1, 2)
        vertices, indices = np.unique(xy, axis=0, return_inverse=True)
        mesh = trimesh.creation.extrude_triangulation(
            vertices, indices.reshape(-1, 3), end - start
        )
    mesh.apply_transform(transform)
    return mesh


def _arch(width, height):
    r = width / 2
    angles = np.linspace(0, pi, 13)
    return Polygon(
        [(-r, 0), (r, 0), *zip(r * np.cos(angles), height - r + r * np.sin(angles))]
    )


def _dormer(parts, direction, center, width, height, round_light=False):
    """The wall, recess, mullions and curved surround have separate depths."""
    arch = _arch(width, height)
    if round_light:
        # The 2013 east detail shows a circular light inside an ogee hood.
        right = np.array(
            [
                (0.5, 0),
                (0.5, 0.39),
                (0.46, 0.57),
                (0.35, 0.70),
                (0.19, 0.80),
                (0.08, 0.90),
                (0, 1.0),
            ]
        )
        outline = np.vstack((right, right[-2::-1] * (-1, 1)))
        arch = Polygon(outline * (width, height))
        angles = np.linspace(0, 2 * pi, 25)[:-1]
        inner = Polygon(
            zip(0.32 * width * np.cos(angles), height * (0.42 + 0.25 * np.sin(angles)))
        )
    else:
        inner = arch.buffer(-0.145, join_style="mitre")
    add = lambda poly, near, far: _profile(poly, direction, center, near, far)
    parts["slate"].append(add(arch, -1.00 if round_light else -1.65, -0.11))
    parts["stone"].append(add(arch.difference(inner), -0.12, 0.08))
    parts["glass"].append(add(inner, -0.10, -0.065))
    hood = arch.buffer(0.10, join_style="round").difference(arch)
    hood = hood.intersection(box(-width, height - width * 0.62, width, height + 0.11))
    parts["wood"].append(add(hood, -0.24, 0.13))
    parts["stone"].append(
        add(box(-0.55 * width, -0.07, 0.55 * width, 0.055), -0.25, 0.15)
    )
    if not round_light:
        x0, y0, x1, y1 = inner.bounds
        for bar in [
            box(-0.025, y0 - 0.015, 0.025, y1 + 0.015),
            box(x0 - 0.01, 0.52 * height, x1 + 0.01, 0.52 * height + 0.055),
        ]:
            parts["wood"].append(add(bar.intersection(inner), -0.063, 0.002))


def _chimney_breast(parts, station, depth, outward):
    """Fluted wing chimney with the tapered cap and raised hood visible from grade."""
    s, d = station, depth
    parts["brick"].append(_box((s, 108.25, d), (3.28, 2.10, 1.06)))
    parts["brick"].append(
        _band_mesh(
            [
                (s - 1.66, s + 1.66, d - 0.55, d + 0.55, 109.26),
                (s - 1.42, s + 1.42, d - 0.49, d + 0.49, 110.62),
            ]
        )
    )
    for offset in np.linspace(-1.26, 1.26, 6):
        parts["brick"].append(
            _box((s + offset, 108.45, d + outward * 0.555), (0.15, 1.73, 0.09))
        )
    parts["stone"].append(_box((s, 109.32, d), (3.54, 0.14, 1.29)))
    outer = _arch(1.03, 0.59)
    # Clip the small round hood to its visible upper segment.
    hood = outer.difference(outer.buffer(-0.075)).intersection(
        box(-0.70, 0.03, 0.70, 0.50)
    )
    parts["stone"].append(
        _profile(hood, (0, outward), (s, 109.36, d + outward * 0.54), 0, 0.10)
    )
    parts["copper"].append(_box((s, 110.65, d), (3.01, 0.12, 1.13)))
    for offset in np.linspace(-1.16, 1.16, 6):
        parts["brick"].append(_box((s + offset, 110.75, d), (0.22, 0.12, 0.97)))


def _tube(points, radius, segments=5):
    """Closed polygonal ring swept around its axis in a vertical plane."""
    p = np.asarray(points)
    tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(p[1] - p[0], p[2] - p[1])
    normal /= np.linalg.norm(normal)
    radial = np.cross(tangent, normal)
    angles = np.arange(segments) * 2 * pi / segments
    v = p[:, None, :] + radius * (
        np.cos(angles)[None, :, None] * normal
        + np.sin(angles)[None, :, None] * radial[:, None, :]
    )
    i, j = np.indices((len(p), segments))
    a = (i * segments + j).ravel()
    b = (i * segments + (j + 1) % segments).ravel()
    c = ((i + 1) % len(p) * segments + (j + 1) % segments).ravel()
    d = ((i + 1) % len(p) * segments + j).ravel()
    mesh = trimesh.Trimesh(
        v.reshape(-1, 3),
        np.vstack([np.column_stack([a, b, c]), np.column_stack([c, d, a])]),
        process=False,
    )
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _crest(parts, start, stop, height):
    # The repeated ironwork is visible in the source views. Its small-scale
    # pattern and the occluded stretches are inferred within the measured edge.
    p, q = np.asarray(start, dtype=float), np.asarray(stop, dtype=float)
    delta = q - p
    ls = np.linalg.norm(delta)
    along = delta / ls
    count = max(1, round(ls / 0.63))
    width = ls / count
    angle = np.linspace(0, 2 * pi, 11, endpoint=False)
    for i in range(count):
        center = p + along * (i + 0.5) * width
        coords = center + np.cos(angle)[:, None] * along * width * 0.43
        points = np.column_stack(
            (coords[:, 0], height + 0.27 + np.sin(angle) * 0.22, coords[:, 1])
        )
        parts["iron"].append(_tube(points, 0.022, 4))
        if i % 2 == 0:
            st = p + along * i * width
            parts["iron"].append(
                _box((st[0], height + 0.30, st[1]), (0.043, 0.60, 0.043))
            )
    for y in (height + 0.06, height + 0.46):
        parts["iron"].append(
            trimesh.creation.cylinder(
                radius=0.022, sections=5, segment=[(p[0], y, p[1]), (q[0], y, q[1])]
            )
        )


@lru_cache(maxsize=2)
def _course_image(name):
    """Bounded material atlases give the slate and brick courses a metric scale."""
    rng = np.random.default_rng(411)
    if name == "slate":
        w, h = 12, 6  # Nominal 32 cm slate width, 16 cm exposure.
        base, joint = (65, 69, 73), (52, 54, 59)
    else:
        w, h = 8, 3  # About 21 by 8 cm mortar module.
        base, joint = (138, 87, 70), (118, 99, 87)
    image = Image.new("RGB", (2048, 2048), joint)
    draw = ImageDraw.Draw(image)
    for row in range(ceil(image.height / h)):
        for x in range(-w + (w // 2) * (row % 2), image.width, w):
            shade = int(rng.integers(-7, 8))
            color = tuple(v + shade for v in base)
            draw.rectangle((x + 1, row * h + 1, x + w - 1, row * h + h - 1), fill=color)
    return image


def _materials_and_frame(parts, grid):
    center = np.array(grid.project(*CENTER))
    axis = np.array(grid.project(*AXIS[1])) - grid.project(*AXIS[0])
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    transform = np.array(
        [
            [axis[0], 0, normal[0], center[0]],
            [0, 1, 0, 0],
            [axis[1], 0, normal[1], center[1]],
            [0, 0, 0, 1],
        ]
    )
    out = []
    for name, solids in parts.items():
        mesh = trimesh.util.concatenate(solids)
        # Independent face vertices preserve sharp ridges and face-specific UVs.
        mesh.unmerge_vertices()
        rgb, roughness, metallic = MATERIALS[name]
        kw = {
            "name": "SouthHall_roof_" + name,
            "roughnessFactor": roughness,
            "metallicFactor": metallic,
            "baseColorFactor": [*rgb, 255],
        }
        uv = np.zeros((len(mesh.vertices), 2))
        if name in ("slate", "brick"):
            kw.update(
                baseColorFactor=[255] * 4, baseColorTexture=_course_image(name).copy()
            )
            normals = np.repeat(mesh.face_normals, 3, axis=0)
            p = mesh.vertices[mesh.faces.ravel()]
            # Orient slate courses horizontally on steep slopes. Each facet has
            # a horizontal and uphill coordinate in a single bounded UV atlas.
            across = np.column_stack((normals[:, 2], np.zeros(len(p)), -normals[:, 0]))
            lens = np.linalg.norm(across, axis=1)
            flat = lens < 1e-5
            across[flat] = (1, 0, 0)
            across[~flat] /= lens[~flat, None]
            up = np.cross(normals, across)
            centerp = p - (0, 107, 0)
            uv[mesh.faces.ravel()] = np.column_stack(
                (
                    (centerp * across).sum(axis=1) / 54 + 0.5,
                    (centerp * up).sum(axis=1) / 54 + 0.5,
                )
            )
        mesh.visual = TextureVisuals(uv=uv, material=PBRMaterial(**kw))
        mesh.apply_transform(transform)
        out.append(("roof_" + name, mesh))
    return out


def build_south_hall_roof(grid, footprint, survey=None):
    """Return (named roof solids, evidence) in the regional east/up/south frame."""
    center = grid.project(*CENTER)
    if not footprint.covers(Point(center)):
        raise ValueError("South Hall roof controls fall outside the supplied footprint")
    parts = defaultdict(list)
    for rings in ROOF_BANDS.values():
        parts["slate"].append(_band_mesh(rings))
        s0, s1, d0, d1, y = rings[3]
        # A perimeter coping remains hollow across the large upper slopes.
        for d in (d0, d1):
            parts["copper"].append(
                _box(((s0 + s1) / 2, y, d), (s1 - s0 + 0.08, 0.12, 0.10))
            )
        for s in (s0, s1):
            parts["copper"].append(
                _box((s, y, (d0 + d1) / 2), (0.10, 0.12, d1 - d0 + 0.08))
            )
    for d, outward, stations in [
        (9.03, (0, 1), [-9.62, -7.62, -5.60, -1.48, 0.52, 4.55, 6.55, 8.52]),
        (-7.80, (0, -1), [-9.85, -7.77, -2.62, -0.48, 1.58, 6.63, 8.62]),
    ]:
        for s in stations:
            _dormer(parts, outward, (s, 107.32, d), 1.47, 3.17)
    for s, outward, stations in [
        (-23.33, (-1, 0), [-2.65, 0.25, 3.15, 6.05]),
        (22.35, (1, 0), [-2.95, -0.05, 2.85, 5.75]),
    ]:
        for d in stations:
            _dormer(parts, outward, (s, 107.32, d), 1.37, 3.22)
    for s in (-17.9, 16.95):
        for d, outward in [(9.50, 1), (-6.52, -1)]:
            center_d = d if s < 0 else d - 0.17
            _chimney_breast(parts, s, center_d, outward)
            for x in (-2.95, 2.95):
                _dormer(
                    parts,
                    (0, outward),
                    (s + x, 107.43, center_d - 0.42 * outward),
                    0.99,
                    1.56,
                    round_light=True,
                )
    for s in (-12.85, 11.80):
        for d in (-2.40, 4.78):
            parts["brick"].append(_box((s, 111.10, d), (0.65, 3.98, 1.78)))
            parts["copper"].append(_box((s, 113.14, d), (0.76, 0.18, 1.96)))
    for s, d, length in [
        (-5.15, -0.58, 1.92),
        (4.00, -0.69, 1.96),
        (-6.95, 3.29, 1.37),
        (6.00, 3.22, 1.38),
    ]:
        parts["brick"].append(_box((s, 113.62, d), (length, 2.26, 0.60)))
        parts["copper"].append(_box((s, 114.81, d), (length + 0.13, 0.14, 0.73)))
    for d in (-7.02, 8.30):
        _crest(parts, (-12.65, d), (11.39, d), 110.81)
    for lo, hi in [(-21.03, -14.62), (13.9, 20.18)]:
        for d in (-4.30, 7.15):
            _crest(parts, (lo, d), (hi, d), 110.07)
    meshes = _materials_and_frame(parts, grid)
    return meshes, {
        "eave_elevation_m": EAVE_M,
        "frame": "regional X east / Y NAVD88 height / Z south, meters",
        "geometry": "Three mansard and shallow-hip sections, dormer recesses and surrounds, actual roof crest geometry and chimney housings",
        "source": "2021 USGS Alameda LiDAR sections, Daderot 2013 east image pair, c.1885 west archive elevation and UC Berkeley School of Information building description",
        "dormer_counts": {
            "east_center": 8,
            "west_center": 7,
            "north_end": 4,
            "south_end": 4,
            "wing_ox_eyes": 8,
        },
        "estimated": "Material colors, individual slate pattern, dormer section depth, cresting motif, hidden flashing and small trim dimensions",
        "highest_elevation_m": max(float(m.bounds[1, 1]) for _, m in meshes),
        "triangles": {k: len(m.faces) for k, m in meshes},
    }
