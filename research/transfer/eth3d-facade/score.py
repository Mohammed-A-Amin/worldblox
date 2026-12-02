"""Bind independent laser/photo grading to the actual frozen files for this scene."""

import json
import sys
from collections import Counter

from scene import BUILD, HERE, IMAGES, SOURCE, UPSTREAM, bind_geometry, sha, write


def main():
    bind_geometry()
    sys.path.insert(0, str(UPSTREAM))
    import grade as grader

    grader.DATA = SOURCE
    sealed = json.loads((HERE / "sealed-geometries.json").read_bytes())
    summary = {}
    for group in ("a", "b"):
        labels = HERE / f"{group}-labels.json"
        reference = json.loads(labels.read_bytes())
        data = json.loads((HERE / f"{group}-split.json").read_bytes())
        assert reference["image"] == data["evaluation_image"]
        assert reference["source_sha256"] == sha(IMAGES / reference["image"])
        assert reference["geometry_seal_sha256"] == sha(HERE / "sealed-geometries.json")
        for method in ("sparse", "selective"):
            stem = f"{group}-{method}"
            geometry = HERE / f"{stem}.json"
            assert sealed[geometry.name] == sha(geometry)
            model = json.loads(geometry.read_bytes())
            if model["openings"]:
                graded = grader.grade(model, BUILD / f"{stem}.glb", labels)
            else:
                graded = {
                    "exported_quads": 0,
                    "heldout_matched_boxes_at_iou_0_5": 0,
                    "heldout_reference_boxes": len(reference["boxes"]),
                    "unmatched_visible_projected_quads": 0,
                    "unmatched_reference_boxes": len(reference["boxes"]),
                    "projections_outside_annotated_region": 0,
                    "solid_control_hits": 0,
                    "solid_control_total": len(reference["solid_probes"]),
                    "scan": None,
                    "entries": [],
                    "labels_sha256": sha(labels),
                }
            write(HERE / f"{stem}-score.json", graded)
            medians = [
                r["distance_to_nearest_laser"]["median_m"] for r in graded["entries"]
            ]
            summary[stem] = {
                k: graded[k]
                for k in (
                    "exported_quads",
                    "heldout_matched_boxes_at_iou_0_5",
                    "heldout_reference_boxes",
                    "unmatched_visible_projected_quads",
                    "unmatched_reference_boxes",
                    "projections_outside_annotated_region",
                    "solid_control_hits",
                    "solid_control_total",
                )
            }
            summary[stem].update(
                construction_proposals_by_view={
                    n: len(i["windows"])
                    for n, i in json.loads(
                        (HERE / f"{group}-construction.json").read_bytes()
                    ).items()
                },
                statuses=dict(Counter(i["status"] for i in model["attempts"])),
                skip_reason=model.get("skip_reason"),
                min_to_max_per_opening_median_laser_m=[min(medians), max(medians)]
                if medians
                else None,
            )
            print(stem, summary[stem], flush=True)
    write(HERE / "results.json", summary)


if __name__ == "__main__":
    main()
