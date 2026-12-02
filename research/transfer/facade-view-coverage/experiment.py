"""Compare real single-pass camera packets on the requested viewpoint and a reserved camera."""

import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "etrims-windows"))
from geometry import (
    ETH,
    SELECTION,
    conflicts,
    fit_stereo,
    grade_selection,
    read,
    reconstruct,
    write_json,
    write_mesh,
)

OUT = Path("build/facade-view-coverage")


def run(group, selection, areas, *, views=None):
    split = HERE / (group + "-split.json")
    boxes_file = (
        ETH / "opposite-boxes.json"
        if group == "existing"
        else OUT / (group + "-boxes.json")
    )
    boxes = read(boxes_file)
    names = selection["sources"][group]
    if set(boxes) != set(names):
        raise ValueError("Detector cameras differ from registered selection")
    start = perf_counter()
    base = reconstruct(boxes, "selective", split)
    basepath = OUT / (group + "-base.json")
    write_json(basepath, base)
    locked = fit_stereo.run("", "locked", geometry_path=basepath, boxes_path=boxes_file)
    corrected = conflicts.run(group, "conflict", boxes=boxes, base=base, locked=locked)
    mesh = OUT / (group + ".glb")
    if not corrected["openings"] and mesh.exists():
        raise ValueError("Stale mesh in empty result")
    write_mesh(corrected, mesh)
    write_json(OUT / (group + "-geometry.json"), corrected)
    seconds = perf_counter() - start
    measurements = [
        grade_selection.run(
            group, "whole", name, mesh, areas, {}, {}, geometry=corrected
        )
        for name in (
            views if views is not None else (selection["query"], selection["reserved"])
        )
    ]
    receipt = {
        "camera_names": names,
        "detector_passes": 3,
        "source_box_counts": [len(boxes[n]["windows"]) for n in names],
        "accepted_geometry": len(corrected["openings"]),
        "geometry_sha256": corrected.get("mesh_sha256"),
        "elapsed_geometry_seconds": seconds,
        "graded_views": measurements,
    }
    print(
        group,
        receipt["accepted_geometry"],
        [
            (r["matched_boxes"], r["positive_boxes"], r["unmatched_inside_audit"])
            for r in measurements
        ],
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    selection = read(HERE / "selection.json")
    areas = {
        **read(SELECTION / "evaluation-areas.json"),
        **read(HERE / "reserved-labels.json"),
    }
    result = {
        name: run(name, selection, areas)
        for name in ("existing", "nearest", "coverage")
    }
    write_json(HERE / "results.json", result)
