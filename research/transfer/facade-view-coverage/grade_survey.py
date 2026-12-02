"""Reopen station-one candidates and score only on separate cameras and station two."""

import argparse
import sys
from hashlib import sha256

import numpy as np
from experiment import HERE, OUT, SELECTION, grade_selection, read, write_json
from fit import cameras
from geometry import STEREO, VIEWS
from grade_stereo import scan_targets
from observability import measured_wall

STATION = "scan2.ply"


def ensure(seal, geometry, mesh):
    if seal["sha256"] != geometry.get("mesh_sha256") or seal["openings"] != len(
        geometry["openings"]
    ):
        raise ValueError("Changed geometry receipt")
    if geometry["openings"] and sha256(mesh.read_bytes()).hexdigest() != seal["sha256"]:
        raise ValueError("Changed sealed GLB")


def courtyard():
    groups = read(HERE / "survey-courtyard-seal.json")["groups"]
    areas = {
        **read(SELECTION / "evaluation-areas.json"),
        **read(HERE / "reserved-labels.json"),
    }
    marks = read(STEREO / "heldout-corners.json")
    camera_marks = {k: v for k, v in marks.items() if k.endswith(".JPG")}
    cams = cameras(list(camera_marks), {k: [1000, 666] for k in camera_marks})
    scan = scan_targets(camera_marks, cams, station=STATION)
    out = {}
    for key, receipt in groups.items():
        views = (
            ["DSC_" + n + ".JPG" for n in VIEWS[key]]
            if key in VIEWS
            else [read(HERE / (key + "-split.json"))["evaluation_image"]]
        )
        walls = {}
        if key.startswith("anchor"):
            for k in views:
                cam = cameras([k], {k: [1000, 666]})[k]
                try:
                    walls[k] = measured_wall(k, cam, areas[k], station=STATION)
                except ValueError as exc:
                    walls[k] = {"unavailable": str(exc)}
        arms = {}
        for policy in ("missing", "geometry", "local", "photo_layout", "photo_texture"):
            photographed = policy.startswith("photo")
            if photographed:
                tag = policy.split("_")[1].replace("layout", "geometry")
                mesh = OUT / (key + "-layout-" + tag + ".glb")
                seal = read(HERE / "layout-results.json")[key]["arms"][tag]
                seal = {"sha256": seal["mesh_sha256"], "openings": seal["openings"]}
            else:
                mesh = OUT / ("survey-courtyard-" + key + "-" + policy + ".glb")
                seal = receipt["arms"][policy]
            g = read(mesh.with_suffix(".json"))
            ensure(seal, g, mesh)
            rows = []
            for name in views:
                grade = grade_selection.run(
                    key, policy, name, mesh, areas, marks, scan, geometry=g
                )
                if name in walls and "normal" in walls[name]:
                    c, n = (
                        np.array(walls[name]["center"]),
                        np.array(walls[name]["normal"]),
                    )
                    grade["matched_distance_to_scanned_wall_m"] = [
                        {
                            "source_index": i,
                            "audit_index": j,
                            "center_distance": float(
                                abs(
                                    (
                                        np.array(g["openings"][i]["corners_m"]).mean(0)
                                        - c
                                    )
                                    @ n
                                )
                            ),
                            "corner_distances": abs(
                                (np.array(g["openings"][i]["corners_m"]) - c) @ n
                            ).tolist(),
                        }
                        for i, j in grade["pairs"]
                    ]
                rows.append(grade)
            arms[policy] = rows
        out[key] = {"views": views, "walls": walls, "arms": arms}
    write_json(
        HERE / "survey-courtyard-grades.json", {"station": STATION, "groups": out}
    )


def facade():
    sys.path.insert(0, str(HERE.parent / "eth3d-facade"))
    from scene import HERE as site
    from scene import IMAGES, SOURCE, bind_geometry

    bind_geometry()
    import grade

    grade.DATA = SOURCE
    out = {}
    for key, receipt in read(HERE / "survey-facade-seal.json")["groups"].items():
        labels = site / (key + "-labels.json")
        data = read(labels)
        if (
            data["image"] in receipt["construction"]
            or data["source_sha256"]
            != sha256((IMAGES / data["image"]).read_bytes()).hexdigest()
        ):
            raise ValueError("Evaluation view mismatch")
        result = {}
        for arm, seal in receipt["arms"].items():
            file = OUT / ("survey-facade-" + key + "-" + arm + ".glb")
            g = read(file.with_suffix(".json"))
            ensure(seal, g, file)
            if g["openings"]:
                row = grade.grade(g, file, labels, station=STATION)
            else:
                row = {
                    "exported_quads": 0,
                    "heldout_matched_boxes_at_iou_0_5": 0,
                    "heldout_reference_boxes": len(data["boxes"]),
                    "unmatched_visible_projected_quads": 0,
                    "unmatched_reference_boxes": len(data["boxes"]),
                    "projections_outside_annotated_region": 0,
                    "solid_control_hits": 0,
                    "solid_control_total": len(data["solid_probes"]),
                    "entries": [],
                }
            result[arm] = row
        out[key] = result
    write_json(HERE / "survey-facade-grades.json", {"station": STATION, "groups": out})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=("facade", "courtyard"))
    if p.parse_args().scene == "courtyard":
        courtyard()
    else:
        facade()
