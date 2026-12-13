"""Read Morgan Hall's frozen native host and cached 2021 returns."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from benchmark_native import geometry_columns, load_place, once, read
from returns_fit import extract
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
CAMPUS = HERE.parents[1] / "ground-photo-campus-v2"
FEATURE = "w24024680"
DATASET = "CA_AlamedaCo_3_2021"


def main():
    manifest = read(CAMPUS / "Rebuilt/geometry/manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    payload, placements, blobs, _, _ = load_place(once(CAMPUS))
    scale = payload["metersPerStud"]
    assert scale == manifest["meters_per_stud"]
    meshes = []
    for part in payload["meshes"]:
        if FEATURE in part["node"]:
            xyz = (geometry_columns(part, blobs[part["key"]])[0] + part["center"]) * scale + origin
            meshes.append((part, xyz))

    region = Polygon([(245, 193), (281, 193), (281, 270), (245, 270)])
    raw = extract(Grid(manifest["bounds_wsen"]), region, DATASET, classes=tuple(range(19)), point_source_ids=True)
    assert len(raw) and meshes
    np.save(HERE / "survey-2021.npy", raw)
    east_edges = [
        edge for edge in read(Path("build/wall-observability/edges.json"))["features"].values()
        if edge["feature"] == FEATURE and edge["outward"][0] > 0.9
    ]
    results = []
    for edge in east_edges:
        start = np.array(edge["start"])
        axis = np.array(edge["axis"])
        outward = np.array(edge["outward"])
        candidates = []
        for part, xyz in meshes:
            delta = xyz[..., [0, 2]] - start
            station = delta @ axis
            normal = delta @ outward
            near = (np.abs(normal).max(axis=1) < 0.095)
            near &= (station.min(axis=1) >= -0.10) & (station.max(axis=1) <= edge["length_m"] + 0.10)
            if np.any(near):
                candidates.append(dict(node=part["node"], key=part["key"], triangles=int(near.sum()),
                                       first_face=int(np.flatnonzero(near)[0]),
                                       wall_elevation_bounds_m=[float(xyz[near, :, 1].min()), float(xyz[near, :, 1].max())],
                                       wall_station_bounds_m=[float(station[near].min()), float(station[near].max())]))
        matching_modules = []
        for item in placements["modules"]:
            if item.get("feature") != FEATURE:
                continue
            center = np.array(item["xyz"]) + origin
            delta = center[[0, 2]] - start
            station, normal = float(delta @ axis), float(delta @ outward)
            if np.dot(item["along"], axis) > 0.995 and 0 < station < edge["length_m"] and abs(normal) < 0.30:
                matching_modules.append(dict(id=item["id"], wall=item["wall"], kit=item["kit"],
                                             station_m=station, outward_m=normal, elevation_m=center[1]))
        survey_ground = []
        raw_delta = raw[:, :2] - start
        raw_station, raw_normal = raw_delta @ axis, raw_delta @ outward
        for station in np.arange(2, edge["length_m"] - 1, 4):
            ground = raw[(abs(raw_station - station) < 1) & (raw_normal > 1) & (raw_normal < 3), 2]
            near_ground = ground[(ground > 78) & (ground < 82)]
            if len(near_ground):
                survey_ground.append(dict(station_m=station, count=len(near_ground),
                                          median_elevation_m=float(np.median(near_ground))))

        results.append(dict(edge=edge, native_meshes=candidates, native_modules=matching_modules, surveyed_apron_samples=survey_ground))
    result = dict(place=str(once(CAMPUS)), origin_east_up_south_m=origin.tolist(), meters_per_stud=scale,
                  raw_2021_points=len(raw), edges=results)
    (HERE / "native-survey-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print([(row["edge"]["id"], row["native_meshes"], len(row["native_modules"])) for row in results])
    print(DATASET, len(raw))


if __name__ == "__main__":
    main()
