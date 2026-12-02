"""Re-extract untrimmed map corners, testing both sides at both ends in original LAZ."""

from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from grade import station
from points import HERE, digest, extract
from shell_trial import CROP, OUT, REGION, load

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

FOLDER = OUT / "corners"


def selection():
    original = load(CROP / "edges.json")
    gates = load(OUT / "construction.json")["wall_corner_gates"]
    manifest = load(REGION / "manifest.json")
    sources = load(REGION / "sources.json")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    osm, _, p = load_map(grid, Path(".cache/osm"))
    assert p["responses_sha256"] == original["map"]
    polygons = {i: poly for i, poly, _ in osm}
    legs = {}
    for side in gates:
        if not side["shared_wall_offset_supported"]:
            continue
        edge = original["features"][side["id"]]
        coords = np.asarray(
            shapely.orient_polygons(polygons[edge["feature"]]).exterior.coords
        )[:-1]
        n = len(coords)
        i = edge["edge_index"]
        assert np.allclose(coords[i], edge["start"])
        for endpoint, role, j, forward in [
            ("start", "main", i, True),
            ("start", "adjacent", i - 1, False),
            ("end", "main", i, False),
            ("end", "adjacent", i + 1, True),
        ]:
            a, b = coords[j % n], coords[(j + 1) % n]
            axis = (b - a) / np.linalg.norm(b - a)
            normal = np.array([axis[1], -axis[0]])
            corner = a if forward else b
            if not forward:
                axis = -axis
            extent = min(2.5, float(np.linalg.norm(b - a)))
            key = f"{side['id']}/{endpoint}/{role}"
            actual = np.array(
                [
                    corner - normal * 3,
                    corner + normal * 3,
                    corner + extent * axis + normal * 3,
                    corner + extent * axis - normal * 3,
                ]
            )
            # The shared cropper removes two metres at the ends of its virtual
            # support. These padding coordinates retain the complete actual leg.
            legs[key] = {
                "parent_edge": side["id"],
                "role": role,
                "endpoint": endpoint,
                "source_wall_m": side["wall_m"],
                "source_roof_m": side["roof_m"],
                "usable_length_m": extent,
                "start": (corner - 2 * axis).tolist(),
                "axis": axis.tolist(),
                "outward": normal.tolist(),
                "length_m": 4 + extent,
                "bounds": shapely.Polygon(actual).bounds,
            }
    return grid, legs, {"selected_sides": len(legs) // 4}, sources


def assess(raw, leg):
    if leg["usable_length_m"] < 1:
        return {"status": "adjacent_side_short", "raw": len(raw)}
    obs = station(raw)
    floor = raw[(raw[:, 1] >= 1.5) & (raw[:, 3] == 2)]
    roof = raw[(raw[:, 1] <= -1.5) & (raw[:, 4] == 1)]
    state = {
        "status": obs["status"],
        "raw": len(raw),
        "raw_within_050m": int((raw[:, 0] <= 2.5).sum()),
    }
    if "roof_edge_m" not in obs:
        return state
    state["roof_m"] = obs["roof_edge_m"]
    if "wall_plane_m" not in obs:
        state["status"] = "no_wall_cluster"
        return state
    wall = obs["wall_plane_m"]
    state["wall_m"] = wall
    if abs(wall - obs["roof_edge_m"]) > 0.25:
        state["status"] = "local_wall_roof_differ"
        return state
    if leg["role"] == "main" and (
        abs(wall - leg["source_wall_m"]) > 0.35
        or abs(obs["roof_edge_m"] - leg["source_roof_m"]) > 0.35
    ):
        state["status"] = "corner_differs_from_source_side"
        return state
    lo = np.quantile(floor[:, 2], 0.25)
    hi = np.median(roof[:, 2])
    along, across, z, _, first, nr = raw.T
    near = (
        (along <= 2.5)
        & (abs(across - wall) <= 0.25)
        & (first == 1)
        & (nr == 1)
        & (z > lo + 0.2 * (hi - lo))
        & (z < lo + 0.8 * (hi - lo))
    )
    state["near_wall_returns"] = int(near.sum())
    state["status"] = (
        "observed_joint" if near.sum() >= 2 else "no_wall_returns_near_endpoint"
    )
    return state


def run():
    extract("berkeley", Path(".cache"), FOLDER, selection())
    src = load(FOLDER / "edges.json")
    grades = {}
    for flight in ("primary_lidar", "evaluation_only_lidar"):
        p = FOLDER / (flight + ".npz")
        assert digest(p) == src["flights"][flight]["cropped_sha256"]
        with np.load(p) as f:
            result = {k: assess(f[k], v) for k, v in src["features"].items()}
        if flight == "primary_lidar":
            write_json(FOLDER / "frozen-primary.json", result)
        grades[flight] = result
    outcome = {}
    for s in sorted({r["parent_edge"] for r in src["features"].values()}):
        keys = [k for k, v in src["features"].items() if v["parent_edge"] == s]
        own = [grades["primary_lidar"][k] for k in keys]
        earlier = [grades["evaluation_only_lidar"][k] for k in keys]
        good = lambda r: r["status"] == "observed_joint"
        outcome[s] = {
            "primary_supported_legs": sum(map(good, own)),
            "older_supported_legs": sum(map(good, earlier)),
            "jointly_supported_legs": sum(
                good(a)
                and good(b)
                and abs(a["roof_m"] - b["roof_m"]) <= 0.35
                and abs(a["wall_m"] - b["wall_m"]) <= 0.35
                for a, b in zip(own, earlier, strict=True)
            ),
        }
    stats = {
        k: dict(Counter(r["status"] for r in v.values())) for k, v in grades.items()
    }
    write_json(
        HERE / "berkeley-shell-corners.json",
        {
            "protocol_sha256": digest(HERE / "shell-corners-protocol.md"),
            "frozen_primary_sha256": digest(FOLDER / "frozen-primary.json"),
            "flights": src["flights"],
            "leg_counts": stats,
            "complete_side_counts": {
                k: sum(r[k] == 4 for r in outcome.values())
                for k in next(iter(outcome.values()))
            },
            "locations": src["features"],
            "grades": grades,
            "sides": outcome,
        },
    )


if __name__ == "__main__":
    run()
