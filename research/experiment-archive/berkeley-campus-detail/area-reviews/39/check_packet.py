"""Validate source landmarks and quantify a rejected east-frontage registration."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def pixel_pairs(value):
    if len(value) == 2 and all(isinstance(v, int) for v in value):
        yield value
    else:
        for child in value:
            yield from pixel_pairs(child)


def main():
    review = load("review.json")
    landmarks = load("landmarks.json")
    native = load("native-controls.json")
    registry = json.loads((HERE.parents[2] / "wall-observability/edges.json").read_text())["features"]
    edge = registry[review["priority_wall"]["edge_id"]]
    mesh = native["meshes"]["r02_c06_w874446648_0_0_0_building-wall-finish"]

    def station(x, z):
        return sum((v - o) * u for v, o, u in zip((x, z), edge["start"], edge["axis"]))

    def offset(x, z):
        return sum((v - o) * n for v, o, n in zip((x, z), edge["start"], edge["outward"]))

    on_plane = [station(x, z) for x, z in mesh["wall_plan_vertices_east_south_m"]
                if abs(offset(x, z)) < 0.01]
    assert min(on_plane) > -0.01 and abs(max(on_plane) - edge["length_m"]) < 0.01

    east = landmarks["physics-ground-0.jpg"]
    first, *holdouts, last = east["cornice_underside_points_south_to_north"]
    dx, dy = last[0] - first[0], last[1] - first[1]
    deviations = [round((dy * (x - first[0]) - dx * (y - first[1])) /
                        math.hypot(dx, dy), 2) for x, y in holdouts]
    door_mesh = native["meshes"]["r02_c06_w874446648_0_1_0_mapped_doors"]
    door_clusters = [[], []]
    for x, y, z in door_mesh["positions_east_up_south_m"]:
        door_clusters[int(station(x, z) > edge["length_m"] / 2)].append((station(x, z), y))
    (left, _), (right, _) = east["approximate_outer_cornice_ends_south_to_north"]
    trials = []
    for side, cluster in zip(("northern", "southern"), door_clusters):
        stations, elevations = zip(*cluster)
        projected = (right - east[f"{side}_portal_lintel_center"][0]) / (right - left) * edge["length_m"]
        center = (min(stations) + max(stations)) / 2
        trials.append({
            "portal": side,
            "screen_linear_trial_station_m": round(projected, 3),
            "native_marker_center_station_m": round(center, 3),
            "trial_minus_native_m": round(projected - center, 3),
            "native_marker_bottom_and_top_m": [min(elevations), max(elevations)],
        })
    count = 0
    for photo in review["photos"]:
        name = photo["file"]
        info = subprocess.check_output(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(HERE / name)], text=True)
        w, h = [int(row.split()[-1]) for row in info.splitlines()[1:]]
        assert [w, h] == photo["dimensions_px"], name
        if photo.get("sha1"):
            assert hashlib.sha1((HERE / name).read_bytes()).hexdigest() == photo["sha1"]
        for marks in landmarks.get(name, {}).values():
            for x, y in pixel_pairs(marks):
                assert 0 <= x < w and 0 <= y < h, (name, x, y)
                count += 1
    assert count > 100
    checks = {
        "photos_verified": len(review["photos"]),
        "landmark_points_in_bounds": count,
        "east_native_plan_span_m": [round(min(on_plane), 4), round(max(on_plane), 4)],
        "cornice_chord_holdout_discrepancies_px": deviations,
        "door_station_sanity_checks": trials,
        "metric_mesh_accepted": False,
    }
    (HERE / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
