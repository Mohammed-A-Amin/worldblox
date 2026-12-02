"""Propagate the frozen image schedule into real calibrated reconstruction and grade the emitted mesh."""

import json
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
ETH = STUDIES / "eth3d-openings"
STEREO = STUDIES / "facade-stereo"
SELECTION = STUDIES / "facade-selection"
sys.path[:0] = [str(ETH), str(STEREO), str(SELECTION)]
import conflicts
import fit_stereo
import grade_selection
from fit import write_mesh
from plane_sweep import reconstruct

from worldblox.export import write_json

OUTPUT = Path("build/etrims-windows")
VIEWS = {
    "first": ["0293", "0291", "0289"],
    "opposite": ["0321", "0307", "0300", "0301", "0303", "0306"],
}


def read(path):
    return json.loads(path.read_bytes())


def reconstruct_group(group, policy, live):
    name = group + "-" + policy
    prefix = "" if group == "first" else "opposite-"
    split = ETH / (prefix + "split.json")
    members = read(split)["construction"]
    if policy == "learned":
        boxes = {
            k: {
                "size": live[k]["detector_size"],
                "sha256": live[k]["input_sha256"],
                "windows": live[k]["detections"],
            }
            for k in members
        }
    elif policy == "all":
        boxes = read(
            ETH / "sliced-boxes.json"
            if group == "first"
            else OUTPUT / "opposite-all.json"
        )
    else:
        boxes = read(
            ETH
            / ("construction-boxes.json" if group == "first" else "opposite-boxes.json")
        )
    if set(boxes) != set(members):
        raise ValueError("Construction view mismatch")
    boxes_path = OUTPUT / (name + "-source.json")
    write_json(boxes_path, boxes)
    base = reconstruct(boxes, "selective", split)
    base_path = OUTPUT / (name + "-base.json")
    write_json(base_path, base)
    locked = fit_stereo.run(
        prefix, "locked", geometry_path=base_path, boxes_path=boxes_path
    )
    corrected = conflicts.run(group, "conflict", boxes=boxes, base=base, locked=locked)
    mesh = OUTPUT / (name + ".glb")
    if not corrected["openings"] and mesh.exists():
        raise ValueError("Stale non-empty mesh")
    write_mesh(corrected, mesh)
    write_json(OUTPUT / (name + "-emitted.json"), corrected)
    return (
        mesh,
        corrected,
        {
            "accepted_openings": len(corrected["openings"]),
            "conflicting_pairs": len(corrected["conflict_pairs"]),
            "input_boxes": [len(boxes[k]["windows"]) for k in members],
            "mesh_sha256": corrected.get("mesh_sha256"),
            "source_detections_sha256": sha256(boxes_path.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    live = {
        Path(k).name: v
        for k, v in read(OUTPUT / "courtyard-live.json")["views"].items()
    }
    areas = read(SELECTION / "evaluation-areas.json")
    marks = read(STEREO / "heldout-corners.json")
    scan = read(STEREO / "scan-corners.json")
    output = {}
    for policy in ("full", "all", "learned"):
        receipt = {
            "groups": {},
            "measurements": [],
            "detector_passes": {"full": 6, "all": 30, "learned": 24}[policy],
        }
        for group, views in VIEWS.items():
            mesh, geometry, counts = reconstruct_group(group, policy, live)
            receipt["groups"][group] = counts
            for view in views:
                result = grade_selection.run(
                    group,
                    policy,
                    "DSC_" + view + ".JPG",
                    mesh,
                    areas,
                    marks,
                    scan,
                    geometry=geometry,
                )
                receipt["measurements"].append(result)
        output[policy] = receipt
        print(policy, receipt["groups"], flush=True)
    write_json(HERE / "calibrated-results.json", output)
