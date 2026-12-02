"""Grade the sealed F30 split; the evaluation oracle may never enter the router."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from grade import report
from select_seed import digest


def main():
    request = json.loads((HERE / "frozen-request.json").read_bytes())
    output = json.loads((HERE / "frozen-one.json").read_bytes())
    oracle = json.loads((HERE / "oracle.json").read_bytes())
    assert output["request_sha256"] == digest(HERE / "frozen-request.json")
    assert output["request_sha256"] == oracle["before_oracle_request_sha256"]
    assert digest(HERE / "frozen-one.json") == oracle["before_oracle_one_sha256"]
    assert digest(HERE / "route.py") == request["rule_sha256"]
    assert (
        digest(HERE.parent / "select_seed.py")
        == request["fixed_template_method_sha256"]
    )
    assert digest(HERE / "PROTOCOL.md") == request["protocol_sha256"]
    assert request["selected"] is None and output["spent_examples"] == 0
    assert output["one"] == request["zero"]
    truths = oracle["visible_assemblies"]
    mpp = oracle["scale_bar"]["metres_per_px"]
    scores = {}
    for name, boxes in (
        ("zero", request["zero"]),
        ("guarded", output["one"]),
        ("oracle", truths),
    ):
        scores[name] = {
            "all": [report(boxes, truths, t, mpp) for t in (0.50, 0.75)],
            "per_elevation_at_iou_050": {
                panel: report(
                    [v for v in boxes if v["panel"] == panel],
                    [v for v in truths if v["panel"] == panel],
                    0.50,
                    mpp,
                )
                for panel in ("north", "west")
            },
        }
    summary = {
        "data_split": "New north and west elevations of the F29 house, same drafter and subject",
        "request_sha256": output["request_sha256"],
        "one_sha256": digest(HERE / "frozen-one.json"),
        "oracle_sha256": digest(HERE / "oracle.json"),
        "candidate_families_evaluated": len(request["candidates"]),
        "candidate_families_qualified": sum(
            bool(c["qualified_novel"]) for c in request["candidates"]
        ),
        "effort": {
            "detector_forwards": 6,
            "elevation_regions": 2,
            "calibration_bar_endpoints": 2,
            "zero_one_oracle_opening_annotations": [0, 0, len(truths)],
            "paid_agent_calls": 0,
        },
        "newly_authorized_aperture_outlines": 0,
        "per_strategy": scores,
    }
    (HERE / "results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    for s in scores["guarded"]["all"]:
        print(
            s["threshold"],
            s["count"],
            s["matched"],
            s["false_positive"],
            s["missed"],
            s["precision"],
            s["recall"],
            s["matched_width_mae_m"],
            s["missed_ids"],
        )
    print(
        {
            p: (s["matched"], s["truth_count"], s["count"])
            for p, s in scores["guarded"]["per_elevation_at_iou_050"].items()
        }
    )


if __name__ == "__main__":
    main()
