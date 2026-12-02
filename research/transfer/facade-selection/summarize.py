"""Reduce the three decision experiments to reproducible denominators and operating costs."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def camera_groups(records):
    summary = {}
    for mode in sorted({r["mode"] for r in records}):
        rows = [r for r in records if r["mode"] == mode]

        def total(field):
            return sum(r[field] for r in rows)

        hits = total("matched_boxes")
        unmatched = total("unmatched_inside_audit")
        windows = total("positive_boxes")
        summary[mode] = {
            "independent_construction_camera_groups": len({r["surface"] for r in rows}),
            "evaluation_photos": len(rows),
            "annotated_window_observations": windows,
            "matched_observations": hits,
            "unmatched_emitted_in_audit": unmatched,
            "precision_in_audits": hits / (hits + unmatched)
            if hits + unmatched
            else None,
            "recall_in_audits": hits / windows,
            "labeled_solid_area_px2": total("total_labeled_solid_px2"),
            "covered_solid_area_px2": total("covered_labeled_solid_px2"),
            "cameras_with_scan_corner_error": {
                r["camera"]: {
                    "n": r["matched_scan_backed_corners"],
                    "med_p90_m": r["scan_backed_corner_error_med_p90_m"],
                }
                for r in rows
                if r["matched_scan_backed_corners"]
            },
            "masonry_probe_occupancy": {
                r["camera"]: bool(r["disputed_coverage"])
                for r in rows
                if r["disputed_probe"]
            },
        }
    return summary


def semantic_controls():
    panels = read("panel-evaluation")
    cmp = read("cmp-evaluation")["receipts"]
    result = {}
    for score in {r["min_score"] for r in cmp}:
        rows = [r for r in cmp if r["min_score"] == score]
        fields = (
            "predictions",
            "matched",
            "reference_windows",
            "pure_solid_false_windows",
            "labeled_solid_pixels_under_any_window",
            "labeled_solid_pixels",
        )
        result[str(score)] = {k: sum(r[k] for r in rows) for k in fields}

    def panel_total(mode, kind, field):
        return sum(r[kind][mode][field] for r in panels.values() if kind in r)

    return {
        "cmp": {
            "images": len({r["source"] for r in cmp}),
            "detector_forwards": 11,
            "thresholds": result,
        },
        "hilgard": {
            "positive_photos": 2,
            "solid_panel_photos": 5,
            "total_detector_forwards": 14,
            "modes": {
                k: {
                    "true_window_observations_matched": panel_total(
                        k, "previously_annotated_region", "matches_at_0_5"
                    ),
                    "false_window_centers_on_confirmed_stone": panel_total(
                        k, "central_known_stone", "proposed_in_region"
                    ),
                }
                for k in ("base", "veto")
            },
        },
    }


if __name__ == "__main__":
    output = {
        "selection": "Keep the selective two-camera coplanar-overlap check as a candidate local repair for calibrated imagery. Do not promote expansive or unconditional restrictions or the semantic veto. Fresh camera evidence shows no recall advantage over the fixed baseline, and transfer to new physical sites is unmeasured.",
        "calibrated": camera_groups(read("evaluation")),
        "scope": "Two construction blocks in one ETH3D courtyard use supplied metric camera poses and an automatically reconstructed facade plane. Repeated image observations count separately. Solid areas are sparse annotated diagnostic samples. The new DSC_0307 audit covers an adjoining face with zero validated apertures. The pose-selected DSC_0321 audit checks a visible source face. The five archival solid-panel views are separate 2D ornament examples with no verified world coordinates.",
        "generation_cost": {
            "upstream_detector_forwards": 6,
            "extra_proposal_forwards": 0,
            "additional_human_construction_controls": 0,
            "quads_offered_to_conflict_rule": 16,
            "quads_refined_by_conflict_rule": 2,
            "incremental_wall_seconds_including_serialization": read("followup-timing"),
        },
        "semantic_controls": semantic_controls(),
        "sources": [
            "https://www.eth3d.net/datasets",
            "https://cmp.felk.cvut.cz/~tylecr1/facade/",
            "https://arxiv.org/abs/2303.05499",
            "https://openaccess.thecvf.com/content/CVPR2023/html/Liu_3D_Line_Mapping_Revisited_CVPR_2023_paper.html",
            "https://commons.wikimedia.org/wiki/File:Hilgard_Hall-15.jpg",
        ],
    }
    (HERE / "selection.json").write_text(
        json.dumps(output, indent=1, sort_keys=True) + "\n"
    )
