"""Diagnose detector opportunity on one independently laser-supported wall, after grading."""

import numpy as np
from experiment import ETH, HERE, OUT, read, write_json
from fit import cameras, lift, project
from grade_stereo import scan_targets
from shapely.geometry import Polygon, box

# Corners of the drawn envelopes in the reserved image, including the two clipped
# envelope boundaries. An arch top uses the horizontal bounding station.
QUADS = [
    [[0, 66], [205, 66], [184, 255], [0, 259]],
    [[242, 65], [461, 65], [472, 248], [224, 254]],
    [[495, 65], [693, 65], [736, 240], [509, 247]],
    [[755, 65], [843, 65], [902, 233], [802, 238]],
    [[0, 383], [95, 383], [63, 595], [0, 601]],
    [[289, 369], [418, 365], [423, 568], [280, 580]],
    [[591, 357], [705, 350], [730, 542], [610, 549]],
    [[864, 353], [929, 348], [974, 513], [912, 523]],
]


def measured_wall(name, cam, label, *, station=None):
    centers = []
    for coords in label["solids"]:
        quad = np.array(coords)
        # Four interior stations per negative polygon; never sample the prediction.
        means = quad.mean(axis=0)
        centers.append((0.55 * means + 0.45 * quad).tolist())
    marks = {name: {"quads": centers}}
    audit = scan_targets(marks, {name: cam}, station=station)[name]
    pts = np.array([a["xyz_m"] for a in audit.values() if "xyz_m" in a])
    if len(pts) < 8:
        raise ValueError("Insufficient independent wall stations")
    centroid = pts.mean(axis=0)
    _, singular, axes = np.linalg.svd(pts - centroid, full_matrices=False)
    if singular[1] < 0.5 or abs(axes[-1, 2]) > 0.25:
        raise ValueError("Measured negative stations do not span an upright wall")
    residual = abs((pts - centroid) @ axes[-1])
    if np.quantile(residual, 0.9) > 0.12:
        raise ValueError("Independently sampled masonry fails the wall-plane gate")
    return {
        "station_count": len(pts),
        "attempted_stations": len(audit),
        "residual_p90_m": float(np.quantile(residual, 0.9)),
        "center": centroid.tolist(),
        "normal": axes[-1].tolist(),
        "stations": audit,
    }


def diagnosed_sites(cam, label, *, station=None):
    wall = measured_wall("DSC_0308.JPG", cam, label, station=station)
    quads = [
        lift(np.array(q), cam, np.asarray(wall["normal"]), np.asarray(wall["center"]))
        for q in QUADS
    ]
    return quads, wall


def in_camera(cam, dets, quads):
    frame = box(0, 0, *dets["size"])
    result = []
    for quad in quads:
        uv, depth = project(cam["P"], quad)
        p = Polygon(uv) if min(depth) > 0 else Polygon()
        seen = frame.intersection(p)
        overlaps = (
            [
                seen.intersection(box(*b["box"])).area / seen.union(box(*b["box"])).area
                for b in dets["windows"]
            ]
            if seen.area
            else []
        )
        result.append(
            {
                "visible_fraction": seen.area / p.area if p.area else 0,
                "best_source_box_iou": max(overlaps, default=0.0),
            }
        )
    return result


if __name__ == "__main__":
    selection = read(HERE / "selection.json")
    splits = {
        **selection["sources"],
        "on_target": read(HERE / "anchor307-split.json")["construction"],
    }
    boxes = {
        **read(ETH / "opposite-boxes.json"),
        **read(OUT / "coverage-boxes.json"),
        **read(OUT / "nearest-boxes.json"),
        **read(OUT / "new-anchor-boxes.json"),
    }
    cameras_by_name = cameras(list(boxes), {k: b["size"] for k, b in boxes.items()})
    audited = "DSC_0308.JPG"
    quads, surface = diagnosed_sites(
        cameras_by_name[audited], read(HERE / "reserved-labels.json")[audited]
    )
    evidence = {
        k: in_camera(cameras_by_name[k], b, quads)
        for k, b in boxes.items()
        if k != audited
    }
    summaries = {}
    for tag, names in splits.items():
        summary = {}
        for threshold in (0.42, 0.5):
            counts = [
                sum(
                    evidence[n][i]["visible_fraction"] >= 0.4
                    and evidence[n][i]["best_source_box_iou"] >= threshold
                    for n in names
                )
                for i in range(len(quads))
            ]
            summary[str(threshold)] = {
                "matching_source_counts": counts,
                "at_least_two": sum(x >= 2 for x in counts),
                "at_least_one": sum(x >= 1 for x in counts),
            }
        summaries[tag] = summary
    write_json(
        HERE / "observability-results.json",
        {
            "metadata": "Evaluation only. Individual projected openings may share a source detector box. These counts diagnose opportunity and are not algorithmic recall or depth measurements.",
            "masonry_plane": surface,
            "by_camera": evidence,
            "by_packet": summaries,
        },
    )
    print(surface["station_count"], surface["residual_p90_m"], summaries)
