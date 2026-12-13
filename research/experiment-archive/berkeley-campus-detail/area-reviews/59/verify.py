"""Read back the Koshland host and verify cached photo traces from the repository root."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "05"))
from native_subset import item_value, read_native, triangles

FEATURE = "w24024682"
EDGE = FEATURE + "-e0006"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    photos = read(HERE / "photo-traces.json")
    for photo in photos:
        path = DETAIL / photo["cached_file"]
        assert digest(path) == photo["sha256"], path
        with Image.open(path) as source:
            assert list(source.size) == photo["size_px"]
            photo["capture_datetime_exif"] = source.getexif().get(36867)
            annotated = source.convert("RGB")
        draw = ImageDraw.Draw(annotated)
        for label, points in photo["traces"].items():
            assert all(0 <= x < annotated.width and 0 <= y < annotated.height for x, y in points)
            draw.line([tuple(p) for p in points + points[:1]], fill="#ffad30", width=2)
            draw.text(tuple(points[0]), label, fill="#ffad30", stroke_width=1, stroke_fill="black")
        annotated.save(HERE / photo["annotation"])

    edge = read(Path("build/wall-observability/edges.json"))["features"][EDGE]
    start, axis, outward = (np.array(edge[k]) for k in ("start", "axis", "outward"))
    assert outward[1] > 0.99 and axis[0] < -0.99
    assert abs(axis @ outward) < 1e-12
    native = DETAIL / "ground-photo-campus-v2"
    manifest = read(native / "Rebuilt/geometry/manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    place, = native.glob("Roblox Studio/**/*.rbxlx")
    package, spec = read_native(place)
    scale = spec["metersPerStud"]
    assert scale == manifest["meters_per_stud"] == 0.28
    host = []
    for entry in spec["meshes"]:
        if FEATURE not in entry["node"]:
            continue
        xyz = triangles(package, entry, scale, origin)
        xz = xyz[..., [0, 2]] - start
        station = xz @ axis
        offset = xz @ outward
        matches = ((abs(offset).max(axis=1) < .001) & (station.min(axis=1) > -.001)
                   & (station.max(axis=1) < edge["length_m"] + .001))
        record = dict(key=entry["key"], node=entry["node"], total_triangles=len(xyz),
                      mapped_south_plane_triangles=int(matches.sum()))
        if matches.any():
            record["station_elevation_outward_bounds_m"] = [
                [float(values[matches].min()), float(values[matches].max())]
                for values in (station, xyz[..., 1], offset)
            ]
        host.append(record)
    assert any(m["node"].startswith("Collision-") and m["mapped_south_plane_triangles"] == 2 for m in host)
    assert any("wall-finish" in m["node"] and m["mapped_south_plane_triangles"] > 0 for m in host)

    placement = json.loads(item_value(package, "LocalFacadePlacements"))
    modules = placement["modules"]
    for match in re.finditer(rb'<string name="Value">(\[\{"[^<]*?\}\])</string>', package):
        if FEATURE.encode() in match[1]:
            modules += json.loads(match[1])
    feature_modules = [m for m in modules if m.get("feature") == FEATURE or FEATURE in m.get("wall", "")]
    south_modules = [m for m in feature_modules if m.get("wall") == EDGE]
    for m in feature_modules:
        xyz = np.asarray(m["xyz"]) + origin
        xz = xyz[[0, 2]] - start
        if -0.05 <= xz @ axis <= edge["length_m"] + 0.05 and abs(xz @ outward) < .10:
            if m not in south_modules:
                south_modules.append(m)
    (HERE / "native-south-placements.json").write_text(json.dumps(south_modules, indent=2) + "\n")

    surveys = {}
    for name in ("primary_lidar", "evaluation_only_lidar"):
        path = Path("research/berkeley/wall-observability") / (name + "-planes.json")
        report = read(path)
        plane = report["results"][EDGE].copy()
        plane.pop("occupied_1m_along_height", None)
        with np.load(Path("build/wall-observability") / (name + ".npz")) as data:
            raw = data[EDGE]
            assert len(raw) == plane["raw_points"]
        surveys[name] = dict(report=str(path), survey=report["source"]["dataset"], measurements=plane)

    review = {
        "decision": "Evidence only. Metric placement and size of openings are unresolved.",
        "feature": FEATURE,
        "edge": edge,
        "osm_url": "https://www.openstreetmap.org/way/24024682",
        "survey_source_url": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
        "wall_to_native": {
            "equation": "E,S = start + station*axis + outward_offset*outward; studio XYZ = ([E,NAVD88,S] - origin)/meters_per_stud",
            "origin_east_up_south_m": origin.tolist(), "meters_per_stud": scale,
            "native_wall_outward_m": 0,
        },
        "native_host": {"place": str(place), "sha256": digest(place), "chunks": host,
                        "building_placement_count": len(feature_modules),
                        "candidate_south_placements": len(south_modules),
                        "south_placements_file": "native-south-placements.json"},
        "surveys": surveys,
        "photographs": photos,
        "metric_dimensions": {"mapped_wall_span_m": edge["length_m"],
                              "door_width_height_depth_m": None, "window_opening_width_height_depth_m": None},
        "old_visuals_to_suppress": [],
        "verification": {
            "photo_hash_size_exif_and_trace_bounds": "passed",
            "native_south_collision_and_visual_plane_readback": "passed",
            "airborne_crop_counts_match_saved_plane_reports": "passed",
            "photo_overlap": "Wide and close photos agree on a pair of wood doors, with three stacked glazing lights per leaf. The independent campus oblique photo agrees on the recessed entrance and columns.",
            "registration": "The wide and close photos share subject detail on the recess back, without a surveyed point on that plane. The campus oblique shows wall returns but provides no unambiguous metric control on the door or first window row. The 2021 fit grades the main wall plane only. The older airborne crop has zero eligible window-height returns.",
        },
        "remaining_uncertainty": ["Door opening station, threshold elevation and setback", "window aperture pitch, heights and recess depths", "parts of entry beyond the photo boundaries", "photo capture dates"],
    }
    (HERE / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    print("Photo traces, native wall readback and survey crop counts verified.")


if __name__ == "__main__":
    main()
