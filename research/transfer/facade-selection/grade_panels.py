"""Score hand-scoped Hilgard positive windows and known-solid decorated panels."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / "berkeley/automatic-openings"
sys.path.insert(0, str(AUDIT))
from evaluate import measure


def measures(props, labels):
    modes = {"base": props, "veto": [p for p in props if not p["veto_ids"]]}
    fields = ("proposed_in_region", "reference_windows", "matches_at_0_5")
    result = {}
    for mode, kept in modes.items():
        scores = measure(kept, labels)
        result[mode] = {field: scores[field] for field in fields}
    return result


def main():
    source = json.loads((HERE / "panel-candidates.json").read_bytes())
    annotations = json.loads((AUDIT / "labels.json").read_bytes())["views"]
    rows = {}
    for name, image in source.items():
        pred = image["window_candidates"]
        row = {
            "frame_proposals": len(pred),
            "frame_vetoes": sum(bool(p["veto_ids"]) for p in pred),
        }
        if name in annotations:
            assert annotations[name]["sha1"] == image["image_sha1"]
            row["previously_annotated_region"] = measures(pred, annotations[name])
        if name not in ("hilgard-3", "hilgard-4"):
            w, h = image["size"]
            central = {
                "region": [0.15 * w, 0.34 * h, 0.85 * w, 0.70 * h],
                "ignore": [],
                "windows": [],
            }
            row["central_known_stone"] = measures(pred, central)
        rows[name] = row
    (HERE / "panel-evaluation.json").write_text(
        json.dumps(rows, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
