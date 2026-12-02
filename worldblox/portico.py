"""Profiles for a projecting porch, in facade station/height/outward-depth meters."""

import math

import numpy as np
from shapely.geometry import Polygon, box


def portico_profiles(observation):
    """Fit large architectural solids. Hidden thicknesses and individual treads are estimates."""
    points = {key: np.asarray(xyz) for key, xyz in observation["points_m"].items()}
    cap_l, cap_r = (points["canopy_" + side] for side in ("left", "right"))
    pier_l, pier_r = (points["pier_" + side + "_base"] for side in ("left", "right"))
    spring_l, spring_r = (points["arch_" + side] for side in ("left", "right"))
    land_l, land_r = (points["landing_front_" + side] for side in ("left", "right"))
    crown = points["arch_crown"]
    cap_front = (cap_l[2] + cap_r[2]) / 2
    cap_y = (cap_l[1] + cap_r[1]) / 2
    deck_y = (land_l[1] + land_r[1]) / 2
    deck_front = (land_l[2] + land_r[2]) / 2
    # Piers rise from a higher landing at the wall. The forward terrace meets the split flights.
    pier_y = min(pier_l[1], pier_r[1]) - 0.22
    if not (
        0 < deck_y < pier_y < min(spring_l[1], spring_r[1]) < crown[1] < cap_y
        and 0 < cap_front < deck_front
        and cap_l[0] < spring_l[0] < spring_r[0] < cap_r[0]
    ):
        raise ValueError(
            "Architectural controls do not form a projecting arched portico"
        )

    def solid(name, outline, near, far):
        if not outline.is_valid or outline.area <= 0 or near >= far:
            raise ValueError(f"Invalid portico solid: {name}")
        return name, outline, near, far

    yield solid("canopy", box(cap_l[0], cap_y, cap_r[0], cap_y + 0.22), 0, cap_front)
    # The arch soffit is open below the curve, and visible from both sides.
    fraction = np.linspace(-1, 1, 17)
    xs = np.linspace(spring_l[0], spring_r[0], len(fraction))
    spring_y = np.linspace(spring_l[1], spring_r[1], len(fraction))
    curve = spring_y + (crown[1] - spring_y.mean()) * (1 - fraction**2)
    header = Polygon(
        [
            (cap_l[0] + 0.12, spring_l[1]),
            *zip(xs, curve),
            (cap_r[0] - 0.12, spring_r[1]),
            (cap_r[0] - 0.12, cap_y),
            (cap_l[0] + 0.12, cap_y),
        ]
    )
    yield solid("arch", header, cap_front - 0.64, cap_front - 0.10)
    for side, pier, inner in (("left", pier_l, spring_l), ("right", pier_r, spring_r)):
        half_width = abs(pier[0] - inner[0])
        front = pier[2] + 0.18
        yield solid(
            "pier_" + side,
            box(pier[0] - half_width, pier_y, pier[0] + half_width, inner[1]),
            front - 2 * half_width,
            front,
        )

    yield solid("upper_landing", box(cap_l[0], -0.12, cap_r[0], pier_y), 0, cap_front)
    # Use one closed stepped profile per flight so adjacent treads have no interior faces.
    yield solid(
        "front_landing", box(land_l[0], -0.12, land_r[0], deck_y), cap_front, deck_front
    )
    for side, start in (("left", land_l[0]), ("right", land_r[0])):
        end = points[side + "_stair_end_post"][0]
        if (side == "left" and end >= start) or (side == "right" and end <= start):
            raise ValueError("Stair end post is inside the landing")
        count = max(1, math.ceil(deck_y / 0.18))
        stations = np.linspace(end, start, count + 1)
        profile = [(end, -0.12), (start, -0.12), (start, deck_y)]
        for i in range(count, 0, -1):
            profile.extend(
                [
                    (stations[i], i * deck_y / count),
                    (stations[i - 1], i * deck_y / count),
                ]
            )
        yield solid("stairs_" + side, Polygon(profile), cap_front, deck_front)

    # Center stairs connect the front terrace to the higher platform, parallel to the front wall.
    count = max(1, math.ceil((pier_y - deck_y) / 0.18))
    depth = min(deck_front - cap_front, count * 0.28)
    for i in range(count):
        back = cap_front + depth * i / count
        top = pier_y - (pier_y - deck_y) * i / count
        yield solid(
            f"landing_step_{i}",
            box(land_l[0], deck_y, land_r[0], top),
            back,
            back + depth / count,
        )
