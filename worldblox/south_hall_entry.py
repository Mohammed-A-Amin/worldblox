"""South Hall's east entrance in the station, height and depth frame of the CC0 stereo pair."""

from collections import defaultdict

import numpy as np
import trimesh
from shapely.geometry import Polygon, box

from .facades import _extrude
from .portico import portico_profiles


def _arched(left, right, bottom, head, rise):
    center = (left + right) / 2
    theta = np.linspace(0, np.pi, 21)
    crown = np.column_stack(
        (
            center + (right - left) / 2 * np.cos(theta),
            head - rise + rise * np.sin(theta),
        )
    )
    return Polygon([(left, bottom), (right, bottom), *crown])


def _profile(section, back, front):
    return _extrude(
        section,
        np.array([1, 0]),
        np.array([0, 1]),
        np.zeros(2),
        0,
        back,
        front,
        (255, 255, 255),
    )


def _block(center, size):
    return trimesh.creation.box(
        extents=size, transform=trimesh.transformations.translation_matrix(center)
    )


def _turned(x, z, base, height, radius, profile):
    """Turn a normalized baluster profile about the vertical axis."""
    line = [(r * radius, y * height) for r, y in profile]
    mesh = trimesh.creation.revolve(line, sections=12)
    mesh.apply_transform([[1, 0, 0, x], [0, 0, 1, base], [0, -1, 0, z], [0, 0, 0, 1]])
    if mesh.volume < 0:
        mesh.invert()
    return mesh


BALUSTER = [
    (0, 0),
    (0.78, 0),
    (0.78, 0.10),
    (0.55, 0.13),
    (0.5, 0.22),
    (0.85, 0.34),
    (0.94, 0.46),
    (0.71, 0.57),
    (0.42, 0.70),
    (0.42, 0.83),
    (0.7, 0.88),
    (0.76, 0.92),
    (0.76, 1),
    (0, 1),
]
FINIAL = [
    (0, 0),
    (0.7, 0),
    (0.75, 0.06),
    (0.50, 0.12),
    (0.36, 0.22),
    (0.64, 0.34),
    (0.97, 0.48),
    (1, 0.59),
    (0.76, 0.72),
    (0.4, 0.81),
    (0.32, 0.87),
    (0.23, 0.91),
    (0.12, 0.97),
    (0, 1),
]


def build_entry(observation, origin, axis, grade):
    parts = defaultdict(list)
    apertures = []
    normal = np.array([-axis[1], axis[0]])
    transform = np.array(
        [
            [axis[0], 0, normal[0], origin[0]],
            [0, 1, 0, grade],
            [axis[1], 0, normal[1], origin[1]],
            [0, 0, 0, 1],
        ]
    )

    def add(name, mesh):
        parts[name].append(mesh)

    def slab(name, xmin, xmax, ymin, ymax, near, far):
        add(
            name,
            _block(
                [(xmin + xmax) / 2, (ymin + ymax) / 2, (near + far) / 2],
                [xmax - xmin, ymax - ymin, far - near],
            ),
        )

    def remember(section, label):
        s, y = np.array(section.exterior.coords).T
        xz = origin + s[:, None] * axis
        apertures.append(
            {
                "face": label,
                "outline_xyz_m": np.c_[xz[:, 0], grade + y, xz[:, 1]].tolist(),
            }
        )

    def window(section, ledge, door=False, blinds=False, hue=0):
        l, b, r, t = section.bounds
        mid = (l + r) / 2
        remember(section, "east-door" if door else "east-window")
        # Stone/iron casings project at the face, with a real return to the recessed sash.
        outer = section.buffer(0.135 if not door else 0.065, join_style="mitre")
        add("cast_surround", _profile(outer.difference(section), -0.155, 0.12))
        add("cast_bead", _profile(outer.buffer(0.046).difference(outer), 0.04, 0.15))
        inner = section.buffer(-0.065)
        add("window_sash", _profile(section.difference(inner), -0.16, -0.082))
        glass = (
            "door_glass"
            if door
            else ["window_glass_blue", "window_glass_cool", "window_glass_shade"][
                hue % 3
            ]
        )
        add(glass, _profile(inner, -0.19, -0.15))
        if ledge:
            slab("cast_surround", l - 0.20, r + 0.20, b - 0.13, b + 0.02, -0.02, 0.23)
        if door:
            # Primary image DSC04888 shows a pair of dark wood leaves under each arched transom.
            cross = b + (t - b) * 0.60
            add(
                "mahogany",
                _profile(
                    box(l + 0.04, b + 0.04, r - 0.04, cross).difference(
                        box(l + 0.16, b + 0.65, mid - 0.12, cross - 0.16).union(
                            box(mid + 0.12, b + 0.65, r - 0.16, cross - 0.16)
                        )
                    ),
                    -0.143,
                    -0.060,
                ),
            )
            slab("window_sash", l + 0.03, r - 0.03, cross, cross + 0.12, -0.14, -0.056)
            for x in (mid - 0.08, mid + 0.08):
                slab("bronze", x - 0.016, x + 0.016, b + 0.85, b + 1.15, -0.072, -0.017)
        else:
            for frac in (0.27, 0.54, 0.80):
                h = b + (t - b) * frac
                bar = inner.intersection(box(l, h - 0.021, r, h + 0.021))
                if not bar.is_empty:
                    add("window_sash", _profile(bar, -0.142, -0.072))
            bar = inner.intersection(box(mid - 0.023, b, mid + 0.023, t))
            add("window_sash", _profile(bar, -0.143, -0.074))
            if blinds:
                for h in np.arange(b + 0.13, b + (t - b) * 0.46, 0.067):
                    slab("blind_slat", l + 0.08, r - 0.08, h, h + 0.026, -0.148, -0.140)

    for row in observation["openings"]:
        profile = np.array(row["profile_m"])
        l, b = profile.min(axis=0)
        r, t = profile.max(axis=0)
        # The upper row has round heads. The lower row has shallow segmental arches.
        rise = min((r - l) * 0.50, (t - b) * 0.24) if b > 8 else (r - l) * 0.19
        center = (l + r) / 2
        window(
            _arched(l, r, b, t, rise),
            True,
            blinds=any(abs(center - s) < 0.75 for s in (-4, 4.4, 7.6)),
            hue=int(np.argmax(row["observed_rgb"])) if b < 8 else round(center) % 3,
        )

    # Projected off the registered wall plane in DSC04888; the right inner jamb is occluded.
    for left, right in ((-1.63, -0.07), (0.62, 2.06)):
        window(_arched(left, right, 3.49, 7.49, 0.39), False, door=True)
    p = observation["portico"]["points_m"]
    cols = ["left", "right"]
    canopy = [p["canopy_" + s] for s in cols]
    landing = [p["landing_front_" + s] for s in cols]
    x0, x1 = canopy[0][0], canopy[1][0]
    top = np.mean([v[1] for v in canopy])
    depth = np.mean([v[2] for v in canopy])
    lx, rx = landing[0][0], landing[1][0]
    deck = np.mean([v[1] for v in landing])
    front = np.mean([v[2] for v in landing])

    # Berkeley's accessible entrance photograph shows a dark glazed door in the
    # south side of the raised landing, perpendicular to the main facade.
    def landing_side(profile, back, front):
        part = _profile(profile, back, front)
        part.apply_transform([[0, 0, -1, x0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
        part.merge_vertices(merge_norm=True)
        return part

    side_opening = _arched(0.85, 2.11, -0.04, 2.34, 0.14)
    for name, outline, z0, z1 in portico_profiles(observation["portico"]):
        solid = _profile(outline, z0, z1)
        if name == "upper_landing":
            solid.merge_vertices(merge_norm=True)
            solid = trimesh.boolean.difference(
                [solid, landing_side(side_opening, -0.27, 0.16)], engine="manifold"
            )
        add(
            "porch_stone"
            if "step" in name or "stairs" in name or "landing" in name
            else "porch_cast",
            solid,
        )
    add(
        "cast_surround",
        landing_side(side_opening.buffer(0.09).difference(side_opening), -0.14, 0.085),
    )
    light = box(1.00, 0.84, 1.96, 2.02)
    add("accessible_door", landing_side(side_opening.difference(light), -0.18, -0.12))
    add("door_glass", landing_side(light, -0.19, -0.17))
    for mullion in [box(1.46, 0.84, 1.50, 2.02), box(1.00, 1.42, 1.96, 1.47)]:
        add("accessible_door", landing_side(mullion, -0.17, -0.115))

    def rail(a, b, za, ya, yb, spacing=0.24):
        for h, thick, width in (
            (0.065, 0.13, 0.21),
            (0.84, 0.105, 0.255),
            (0.945, 0.065, 0.29),
        ):
            face = Polygon(
                [(a, ya + h), (b, yb + h), (b, yb + h + thick), (a, ya + h + thick)]
            )
            add("porch_cast", _profile(face, za - width / 2, za + width / 2))
        count = max(1, round(abs(b - a) / spacing))
        for v in np.linspace(0, 1, count + 1)[1:-1]:
            x = a + (b - a) * v
            add(
                "balusters",
                _turned(x, za, ya + (yb - ya) * v + 0.19, 0.665, 0.084, BALUSTER),
            )

    def newel(x, z, base, scale=1):
        for w, y, h in (
            (0.55, 0, 0.12),
            (0.45, 0.11, 0.67),
            (0.53, 0.77, 0.13),
            (0.60, 0.88, 0.075),
        ):
            m = _block(
                [x, base + (y + h / 2) * scale, z], [w * scale, h * scale, w * scale]
            )
            add("porch_cast", m)
        add(
            "finials",
            _turned(x, z, base + 0.95 * scale, 0.37 * scale, 0.19 * scale, FINIAL),
        )

    rail(lx, rx, front - 0.12, deck, deck)
    for side, x in (("left", lx), ("right", rx)):
        end = p[side + "_stair_end_post"][0]
        for z in (front - 0.12, depth + 0.14):
            rail(end, x, z, 0.10, deck)
            newel(end, z, 0.08, 0.95)
            newel(x, z, deck, 0.95)
    # Recessed field panels on the front cheek, plus the projecting belt at its head.
    for a, b in zip(np.linspace(lx, rx, 6)[:-1], np.linspace(lx, rx, 6)[1:]):
        rect = box(a + 0.055, 0.18, b - 0.055, deck - 0.23)
        add(
            "porch_cast",
            _profile(
                rect.difference(rect.buffer(-0.07, join_style="mitre")),
                front + 0.006,
                front + 0.08,
            ),
        )
    slab(
        "porch_cast",
        lx - 0.09,
        rx + 0.09,
        deck - 0.18,
        deck - 0.04,
        front - 0.11,
        front + 0.13,
    )

    for side in cols:
        pier = p["pier_" + side + "_base"]
        spring = p["arch_" + side]
        half = abs(pier[0] - spring[0])
        x = pier[0]
        z = pier[2] + 0.18
        for y, dx, dy in (
            (pier[1] - 0.19, 0.08, 0.18),
            (pier[1], 0.04, 0.12),
            (spring[1] - 0.45, 0.09, 0.12),
            (spring[1] - 0.30, 0.15, 0.12),
            (spring[1] - 0.19, 0.21, 0.08),
        ):
            slab(
                "porch_cast",
                x - half - dx,
                x + half + dx,
                y,
                y + dy,
                z - 2 * half - dx,
                z + dx,
            )
        for offset in (-0.43, 0.43):
            cx = x + half * offset
            a = box(
                cx - half * 0.29, pier[1] + 0.18, cx + half * 0.29, spring[1] - 0.57
            )
            add(
                "porch_panel",
                _profile(
                    a.difference(a.buffer(-0.042, join_style="mitre")),
                    z + 0.006,
                    z + 0.071,
                ),
            )
        for sx in np.linspace(x - half * 0.77, x + half * 0.77, 8):
            slab(
                "porch_cast",
                sx - 0.021,
                sx + 0.021,
                spring[1] + 0.05,
                top - 0.25,
                z + 0.005,
                z + 0.065,
            )

    # Horizontal mouldings, side returns, rooftop balustrade and the small finials.
    for y, spread, h in (
        (top - 0.14, 0.06, 0.09),
        (top + 0.09, 0.14, 0.11),
        (top + 0.20, 0.21, 0.10),
    ):
        slab("porch_cast", x0 - spread, x1 + spread, y, y + h, -0.01, depth + spread)
    for x in (x0 + 0.27, x1 - 0.27):
        newel(x, depth - 0.16, top + 0.30, 0.55)
    for x in np.linspace(x0 + 0.57, x1 - 0.57, 16):
        add("balusters", _turned(x, depth - 0.14, top + 0.32, 0.29, 0.085, BALUSTER))
    slab(
        "porch_cast",
        x0 + 0.34,
        x1 - 0.34,
        top + 0.59,
        top + 0.68,
        depth - 0.24,
        depth - 0.035,
    )
    # Moulded curve follows the measured arch crown and springs. Keep the passage clear.
    left, right = p["arch_left"], p["arch_right"]
    xs = np.linspace(left[0], right[0], 25)
    sy = np.linspace(left[1], right[1], 25)
    curve = sy + (p["arch_crown"][1] - sy.mean()) * (1 - np.linspace(-1, 1, 25) ** 2)
    rim = Polygon([*zip(xs, curve + 0.015), *zip(xs[::-1], (curve + 0.14)[::-1])])
    add("porch_panel", _profile(rim, depth - 0.12, depth - 0.035))
    globe = trimesh.creation.icosphere(subdivisions=2, radius=0.22)
    globe.apply_translation([(x0 + x1) / 2, top - 0.78, depth * 0.56])
    add("globe", globe)
    slab(
        "bronze",
        (x0 + x1) / 2 - 0.018,
        (x0 + x1) / 2 + 0.018,
        top - 0.63,
        top,
        depth * 0.56 - 0.018,
        depth * 0.56 + 0.018,
    )

    result = []
    for name, meshes in parts.items():
        if name in {"porch_stone", "porch_cast"}:
            # Joined tiers and cornices otherwise leave coincident internal faces.
            for piece in meshes:
                piece.merge_vertices(merge_norm=True)
            merged = trimesh.boolean.union(meshes, engine="manifold")
            meshes = [
                trimesh.graph.smooth_shade(
                    merged, angle=np.deg2rad(30), facet_minarea=None
                )
            ]
        batch = []
        size = 0
        for mesh in meshes:
            if batch and size + len(mesh.faces) > 18000:
                result.append((name, trimesh.util.concatenate(batch)))
                batch = []
                size = 0
            batch.append(mesh)
            size += len(mesh.faces)
        if batch:
            result.append((name, trimesh.util.concatenate(batch)))
    for _, mesh in result:
        mesh.apply_transform(transform)
    return result, apertures
