"""Link archive exterior bay pitch to two independently fitted facade photos; audit GIS residuals."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.signal import find_peaks
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def similarity(src, dst):
    mean_src, mean_dst = src.mean(0), dst.mean(0)
    a, b = src - mean_src, dst - mean_dst
    u, s, v = np.linalg.svd(a.T @ b)
    rot = u @ v
    if np.linalg.det(rot) < 0:
        raise ValueError("Plan control points imply an unexpected reflection")
    scale = s.sum() / (a * a).sum()
    return scale * rot, mean_dst - mean_src @ (scale * rot)


def camera_metric(name, record, stations):
    path = Path(".cache/construction-photos") / (record["image_digest"] + ".jpg")
    original = Image.open(path)
    if hashlib.sha1(path.read_bytes()).hexdigest() != record["image_digest"]:
        raise ValueError("Source photograph mismatch")
    ex = original.getexif().get_ifd(34665)
    if ex[41488] != 2:
        raise ValueError("Expected EXIF focal-plane resolution in pixels per inch")
    w, h = record["size"]
    fx = float(ex[37386]) * float(ex[41486]) / 25.4 * w / original.width
    fy = float(ex[37386]) * float(ex[41487]) / 25.4 * h / original.height
    K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
    bs = sorted(
        (np.array(row["box"]) for row in record["full"]),
        key=lambda b: (b[1] + b[3]) / 2,
    )
    groups = []
    for b in bs:
        cy = (b[3] + b[1]) / 2
        if (
            not groups
            or abs(cy - np.mean([(x[3] + x[1]) / 2 for x in groups[-1]])) > h * 0.022
        ):
            groups.append([])
        groups[-1].append(b)
    groups = [g for g in groups if len(g) >= 6]
    if len(groups) != 2:
        raise ValueError("Two rows of >=6 window observations required")
    world, pixels, observations = [], [], []
    for r, g in enumerate(groups):
        g = sorted(g, key=lambda b: (b[0] + b[2]) / 2)
        mid = np.array([(b[:2] + b[2:]) / 2 for b in g])
        dx = np.diff(mid[:, 0])
        gap = int(np.argmax(dx))
        if dx[gap] < 1.5 * np.median(dx):
            raise ValueError("Central interrupted bay not observed")
        order = np.arange(len(g)) - gap - 1
        ids = np.where(order < 0, order, order + 1)
        for b, p, i in zip(g, mid, ids, strict=True):
            if int(i) not in stations:
                continue
            world.append([stations[int(i)], 1 - r])
            pixels.append(p)
            observations.append((r, int(i), b))
    H, _ = cv2.findHomography(np.asarray(world), np.asarray(pixels), 0)
    invK = np.linalg.inv(K)
    a, b = invK @ H[:, 0], invK @ H[:, 1]
    height = np.linalg.norm(b) / np.linalg.norm(a)
    error = np.linalg.norm(
        cv2.perspectiveTransform(np.array(world)[:, None, :], H)[:, 0] - pixels, axis=1
    )
    Hinv = np.linalg.inv(H)
    boxes = []
    for row, i, bs in observations:
        l, t, r, d = bs
        uv = np.array([[[l, t], [r, t], [r, d], [l, d]]], dtype=float)
        xy = cv2.perspectiveTransform(uv, Hinv)[0] * [1, height]
        boxes.append(
            {
                "row": row,
                "bay_from_door": i,
                "center_on_relative_wall_m": xy.mean(0).tolist(),
                "width_m": float(
                    np.mean(
                        [np.linalg.norm(xy[0] - xy[1]), np.linalg.norm(xy[2] - xy[3])]
                    )
                ),
                "height_m": float(
                    np.mean(
                        [np.linalg.norm(xy[0] - xy[3]), np.linalg.norm(xy[1] - xy[2])]
                    )
                ),
            }
        )
    return {
        "source": name,
        "camera_focal_px": [fx, fy],
        "orthogonal_axis_disagreement_deg": float(
            abs(
                90
                - np.rad2deg(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
            )
        ),
        "reprojection_px_median_p90": np.quantile(error, [0.5, 0.9]).tolist(),
        "photo_row_center_pitch_m": height,
        "count": len(boxes),
        "windows_relative_to_lower_row": boxes,
    }


def audit(plan, report, drawing):
    cfg = json.loads((HERE / "archival-registration.json").read_bytes())
    B, _, meta = load_map(Grid(), Path(".cache/osm"))
    footprint = next(p for k, p, t in B if k == "w24025040")
    boundary = np.array(footprint.exterior.coords)
    train = cfg["fit_plan_xy_to_osm_vertex"]
    test = cfg["withheld_plan_xy_to_osm_vertex"]
    A, b = similarity(np.array([p for p, k in train]), boundary[[k for p, k in train]])
    m_per_px = float(np.linalg.norm(A[0]))
    checks = {}
    for phase, pairs in [("fit", train), ("withheld", test)]:
        checks[phase] = [
            {
                "vertex": k,
                "error_m": float(np.linalg.norm(np.asarray(p) @ A + b - boundary[k])),
            }
            for p, k in pairs
        ]
    paper = np.array(Image.open(plan).convert("L"))
    band = cfg["pier_band"]
    xs = np.arange(*band["x_range"])
    ys = np.rint(band["start_y"] + (xs - xs[0]) * band["slope"]).astype(int)
    signal = (
        paper[ys[:, None] + np.arange(band["scan_depth_px"]), xs[:, None]]
        < band["ink_threshold"]
    ).sum(1)
    pk, _ = find_peaks(
        signal,
        distance=band["column_peak_distance_px"],
        prominence=band["prominence_px"],
    )
    piers = xs[pk]
    station = (piers[:-1] + piers[1:]) / 2
    if len(station) != 11:
        raise ValueError("Unexpected number of west portal/arch bays")
    station = (station - station[5]) * m_per_px * np.hypot(1, band["slope"])
    stations = {i - 5: x for i, x in enumerate(station) if i != 5}
    images = json.loads((HERE / "proposals.json").read_bytes())["views"]
    records = [
        camera_metric(k, images[k], stations) for k in ("hilgard-3", "hilgard-4")
    ]
    shared = [
        {(m["row"], m["bay_from_door"]): m for m in r["windows_relative_to_lower_row"]}
        for r in records
    ]
    common = shared[0].keys() & shared[1].keys()
    widths = [abs(shared[0][k]["width_m"] - shared[1][k]["width_m"]) for k in common]
    heights = [abs(shared[0][k]["height_m"] - shared[1][k]["height_m"]) for k in common]
    source_length = (
        np.ptp(
            [
                np.array(p) @ np.array([1, band["slope"]]) / np.hypot(1, band["slope"])
                for p, k in train + test
            ]
        )
        * m_per_px
    )
    report_length = cfg["report_controls"]["overall_longitudinal_ft"] * 0.3048
    return {
        "input_sha256": {
            "2018_pdf": digest(report),
            "1919_pdf": digest(drawing),
            "plan_raster": digest(plan),
        },
        "metres_per_drawing_px": m_per_px,
        "gis_control_errors_m": checks,
        "longitudinal_extent_comparison_m": {
            "projected_major_vertices": float(source_length),
            "engineering_report_nominal": report_length,
        },
        "historic_west_colonnade_pier_x_px": piers.tolist(),
        "bay_pitch_median_m": float(np.median(np.diff(station))),
        "west_osm_span_m": float(np.linalg.norm(boundary[5] - boundary[4])),
        "east_osm_stair_wall_m": float(np.linalg.norm(boundary[10] - boundary[12])),
        "rows_by_photo": records,
        "two_view_agreement": {
            "paired_bays_by_storey": len(common),
            "absolute_width_difference_m_median_p90": np.quantile(
                widths, [0.5, 0.9]
            ).tolist(),
            "absolute_height_difference_m_median_p90": np.quantile(
                heights, [0.5, 0.9]
            ).tolist(),
        },
        "report_nominal_storey_m": cfg["report_controls"][
            "nominal_first_second_storey_ft"
        ]
        * 0.3048,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "report", "drawing", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            audit(args.plan, args.report, args.drawing), indent=2, sort_keys=True
        )
        + "\n"
    )
