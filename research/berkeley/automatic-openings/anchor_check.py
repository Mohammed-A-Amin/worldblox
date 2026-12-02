"""Test whether Hilgard's relative wall registration has a unique geographic metric anchor."""

import argparse
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

WEST_PHOTO = "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/Hilgard-Building.jpg?itok=GiemoM6A"


def named_reference(cache):
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(WEST_PHOTO, timeout=30) as f:
            cache.write_bytes(f.read())
    image = Image.open(cache).convert("RGB")
    image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    det = cv2.SIFT_create()
    west, des = det.detectAndCompute(
        cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY), None
    )
    audit = {}
    labels = json.loads(Path(__file__).with_name("labels.json").read_bytes())["views"]
    for name in ("hilgard-3", "hilgard-4"):
        loc = Path(".cache/construction-photos") / (labels[name]["sha1"] + ".jpg")
        im = Image.open(loc).convert("RGB")
        im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        gps = im.getexif().get_ifd(34853)
        kp, d = det.detectAndCompute(
            cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY), None
        )
        pairs = [
            m
            for m, n in cv2.BFMatcher().knnMatch(d, des, k=2)
            if m.distance < 0.70 * n.distance
        ]
        a = np.float32([kp[m.queryIdx].pt for m in pairs])
        b = np.float32([west[m.trainIdx].pt for m in pairs])
        cv2.setRNGSeed(731)
        h, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        inliers = mask[:, 0].astype(bool) if h is not None else np.zeros(len(a), bool)
        spans = np.ptp(a[inliers], axis=0) if inliers.any() else [0, 0]
        reproj = (
            float(
                np.percentile(
                    np.linalg.norm(
                        cv2.perspectiveTransform(a[inliers, None], h)[:, 0]
                        - b[inliers],
                        axis=1,
                    ),
                    90,
                )
            )
            if inliers.any()
            else None
        )
        audit[name] = {
            "points": len(a),
            "inliers": int(inliers.sum()),
            "source_span_px": list(map(float, spans)),
            "p90_px": reproj,
            "usable_west_view": bool(
                inliers.sum() >= 20 and spans[0] >= 350 and reproj <= 3
            ),
            "source_has_gps_coordinates": 2 in gps and 4 in gps,
        }
    return {
        "url": WEST_PHOTO,
        "sha256": sha256(cache.read_bytes()).hexdigest(),
        "matches": audit,
    }


def measure(results, west_cache):
    grid = Grid()
    buildings, scenery, osm = load_map(grid, Path(".cache/osm"))
    poly = next(p for i, p, _ in buildings if i == "w24025040")
    stairs = [
        f
        for f in scenery.features
        if f.tags.get("highway") == "steps"
        and f.centerline is not None
        and f.centerline.distance(poly) < 4
    ]
    ends = [
        (p, f.id)
        for f in stairs
        for p in (Point(f.centerline.coords[0]), Point(f.centerline.coords[-1]))
    ]
    point, fid = min(ends, key=lambda p: p[0].distance(poly.boundary))
    vertices = list(poly.simplify(0.25).exterior.coords)
    edges = [LineString([a, b]) for a, b in pairwise(vertices)]
    edge = min(edges, key=lambda l: l.distance(point))
    station = edge.project(point)
    mid = edge.interpolate(0.5, normalized=True)
    centroid = poly.centroid
    v = np.asarray([centroid.x - mid.x, centroid.y - mid.y])
    xy = np.asarray([mid.x, mid.y]) + 2 * v / np.linalg.norm(v)
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    shell_height = float(survey.surface(*xy) - survey.ground(mid.x, mid.y))
    pairlist = results["comparisons"]["full_and_crops"]["cross_view"]["correspondences"]
    boxes = np.asarray([row["hilgard_3_xyxy"] for row in pairlist])
    runs = []
    # Exact similarity-scale ambiguity after an arbitrary choice of origin on the facade.
    # These two lifts only test plausible size on that wall, not actual camera pose.
    cx = 510.0  # visible center of the upper stair entrance in the first frontal image
    for scale in (0.04, 0.055):
        lo, hi = (boxes[:, 0].min() - cx) * scale, (boxes[:, 2].max() - cx) * scale
        height = (boxes[:, 3].max() - boxes[:, 1].min()) * scale
        runs.append(
            {
                "illustrative_m_per_px": scale,
                "horizontal_extent_m": float(hi - lo),
                "candidate_window_median_width_m": float(
                    np.median(boxes[:, 2] - boxes[:, 0]) * scale
                ),
                "candidate_height_span_m": float(height),
                "inside_available_horizontal_span": bool(
                    station + lo >= 0 and station + hi <= edge.length
                ),
                "height_span_below_measured_surface": bool(height < shell_height),
            }
        )
    current = json.loads(
        Path("build/berkeley-release-review/selected-street-views.json").read_bytes()
    )
    components = json.loads(Path("research/berkeley/hilgard/results.json").read_bytes())
    calibrated = {n for c in components["components"] for n in c["registered"]}
    return {
        "source_osm_hashes": osm["responses_sha256"],
        "primary_flight_sha256": survey.provenance["primary_lidar"][
            "snapshot_manifest_sha256"
        ],
        "mapped_entrances": len(scenery.entrances.get("w24025040", [])),
        "nearby_stairs": sorted(f.id for f in stairs),
        "closest_stair_end": fid,
        "closest_stair_xy": next(iter(point.coords)),
        "wall_segment_endpoints": list(edge.coords),
        "wall_length_m": edge.length,
        "station_of_stairs_m": station,
        "step_endpoint_to_wall_m": point.distance(edge),
        "midwall_primary_dsm_minus_ground_m": shell_height,
        "illustrative_scales": runs,
        "colmap_pair_overlap": sorted(
            calibrated & {"File:Hilgard Hall-3.jpg", "File:Hilgard Hall-4.jpg"}
        ),
        "previously_selected_street_frames_mentioning_hilgard": sum(
            "w24025040" in str(frame) for frame in current["selected"]
        ),
        "named_west_reference": named_reference(west_cache),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--west-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            measure(json.loads(args.results.read_bytes()), args.west_cache),
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
