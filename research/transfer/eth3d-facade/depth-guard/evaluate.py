"""Reopen the six sealed GLBs and grade their camera and scanner-2 agreement by reference ID."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scene import BUILD, SOURCE, bind_geometry, sha, write

bind_geometry()
import grade

grade.DATA = SOURCE
OUT = BUILD / "depth-guard"


def main():
    seal = json.loads((HERE / "seal.json").read_bytes())
    summary = {}
    for group, s in seal["groups"].items():
        label = HERE.parent / f"{group}-labels.json"
        truth = json.loads(label.read_bytes())
        arms = {}
        for arm, info in s["arms"].items():
            file = OUT / f"{group}-{arm}.glb"
            assert (
                sha(file) == info["mesh_sha256"]
                and sha(file.with_suffix(".json")) == info["json_sha256"]
            )
            model = json.loads(file.with_suffix(".json").read_bytes())
            raw = grade.grade(model, file, label, station="scan2.ply")
            assert (
                len(raw["scan"]["files"]) == 1
                and raw["scan"]["files"][0]["name"] == "scan2.ply"
            )
            write(OUT / f"{group}-{arm}-scores.json", raw)
            image_matches = {}
            for i, j in raw["one_to_one_pairs_at_iou_0_5"]:
                row = raw["entries"][i]
                image_matches[truth["boxes"][j]["id"]] = {
                    "parent_index": model["parent_indices"][i],
                    "iou": row["iou_all_visible_boxes"][j],
                    "median_perimeter_to_scan2_m": row["distance_to_nearest_laser"][
                        "median_m"
                    ],
                }
            joint = sorted(
                k
                for k, v in image_matches.items()
                if v["median_perimeter_to_scan2_m"] <= 0.10
            )
            bad = sorted(set(image_matches) - set(joint))
            arms[arm] = {
                "exported": len(model["openings"]),
                "reference_count": len(truth["boxes"]),
                "photo_matches": len(image_matches),
                "joint_matches": len(joint),
                "matched_but_depth_unsupported": len(bad),
                "photo_false_visible": raw["unmatched_visible_projected_quads"],
                "no_photo_match": raw["unmatched_reference_boxes"],
                "out_of_scope_projections": raw["projections_outside_annotated_region"],
                "solid_hits": raw["solid_control_hits"],
                "solid_count": raw["solid_control_total"],
                "joint_ids": joint,
                "photo_matches_by_id": image_matches,
                "unsupported_ids": bad,
                "reconstruction_sha256": raw["reconstruction_sha256"],
                "scan2": raw["scan"]["files"][0],
                "labels_sha256": sha(label),
                "full_grade_sha256": sha(OUT / f"{group}-{arm}-scores.json"),
            }
        original = arms["keep"]
        for name, result in arms.items():
            result["photo_loss_ids"] = sorted(
                set(original["photo_matches_by_id"])
                - set(result["photo_matches_by_id"])
            )
            result["photo_gain_ids"] = sorted(
                set(result["photo_matches_by_id"])
                - set(original["photo_matches_by_id"])
            )
            result["joint_loss_ids"] = sorted(
                set(original["joint_ids"]) - set(result["joint_ids"])
            )
            result["joint_gain_ids"] = sorted(
                set(result["joint_ids"]) - set(original["joint_ids"])
            )
            print(
                group,
                name,
                result["photo_matches"],
                result["joint_matches"],
                result["matched_but_depth_unsupported"],
                result["photo_false_visible"],
                result["photo_loss_ids"],
                result["joint_gain_ids"],
                result["joint_loss_ids"],
                flush=True,
            )
        summary[group] = arms
    write(
        HERE / "results.json",
        {"seal_sha256": sha(HERE / "seal.json"), "groups": summary},
    )


if __name__ == "__main__":
    main()
