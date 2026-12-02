"""Publish compact held-out and scan checks on all fixed ETH3D camera groups and geometry arms."""

import argparse
import json
from pathlib import Path

import numpy as np
from grade import grade

HERE = Path(__file__).parent.resolve()


def comparison(group, method, geometry, mesh, labels):
    data = json.loads(geometry.read_bytes())
    ref = json.loads(labels.read_bytes())
    e = grade(data, mesh, labels)
    rows = e["entries"]
    scanner = [x["distance_to_nearest_laser"] for x in rows]
    keys = [
        "one_to_one_pairs_at_iou_0_5",
        "heldout_matched_boxes_at_iou_0_5",
        "heldout_reference_boxes",
        "heldout_reference_boxes_clipped_by_photo",
        "unmatched_visible_projected_quads",
        "projections_outside_annotated_region",
        "solid_control_hits",
        "solid_control_total",
        "labels_sha256",
        "heldout_photo_sha256",
        "reconstruction_sha256",
    ]
    return {
        "camera_group": group,
        "method": method,
        "camera": ref["image"],
        "accepted_geometry": len(rows),
        **{k: e[k] for k in keys},
        "matched_ious": [
            rows[i]["iou_all_visible_boxes"][j]
            for i, j in e["one_to_one_pairs_at_iou_0_5"]
        ],
        "matched_center_errors_px": [
            rows[i]["center_error_px_on_visible_bbox"]
            for i, j in e["one_to_one_pairs_at_iou_0_5"]
        ],
        "per_opening_scan_and_assignments": [
            {
                "source_box": r["source_index"],
                "scan_samples": x["perimeter_samples"],
                **d,
                "within_annotated_region": x["within_annotated_region"],
                "image_iou": x["projection_iou"],
                "best_reference": x["best_heldout_box_index"],
            }
            for r, x, d in zip(data["openings"], rows, scanner, strict=True)
        ],
        "median_per_opening_of_median_scan_m": float(
            np.median([d["median_m"] for d in scanner])
        ),
        "worst_per_opening_median_scan_m": max(d["median_m"] for d in scanner),
        "worst_per_opening_p90_scan_m": max(d["p90_m"] for d in scanner),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mesh-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    results = []
    for group, views in [
        ("", ("0289", "0288", "0292")),
        ("opposite-", ("0303", "0301")),
    ]:
        for method in (
            "original",
            "sparse-visible",
            "shared-visible",
            "sweep",
            "selective",
        ):
            src = group + method
            geometry = (
                HERE / (src + "-geometry.json")
                if (group or method != "original")
                else HERE / "geometry.json"
            )
            mesh = (
                a.mesh_dir / (src + ".glb")
                if (group or method != "original")
                else a.mesh_dir / "openings.glb"
            )
            for v in views:
                labels = HERE / (
                    "heldout-labels.json"
                    if v == "0292"
                    else "heldout-" + v + "-labels.json"
                )
                results.append(
                    comparison(group or "first-", method, geometry, mesh, labels)
                )
    a.output.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
