"""Compare reopened meshes to withheld capture points and separate airborne wall returns."""

import sys

import numpy as np
import trimesh
from reconstruct import (
    CAMPUS,
    EDGES,
    HERE,
    KEY,
    ROOT,
    digest,
    eligibility,
    load_split,
    local_xyz,
    pool,
    read,
    write,
)

from worldblox.grid import Grid

sys.path[:0] = [
    str(HERE.parent / "wall-observability"),
    str(HERE.parents[1] / "transfer/facade-view-coverage"),
]
import planes
from grade_relief import intersect


def statistics(observed, prediction):
    hit = np.isfinite(prediction)
    delta = abs(prediction[hit] - observed[hit])
    return {
        "total": len(observed),
        "covered": int(hit.sum()),
        "missing": int((~hit).sum()),
        "within_5cm": int((delta <= 0.05).sum()),
        "within_25cm": int((delta <= 0.25).sum()),
        "mae_covered_m": float(delta.mean()) if len(delta) else None,
        "p90_covered_m": float(np.quantile(delta, 0.9)) if len(delta) else None,
    }


def airborne(label, reg):
    meta = read(EDGES)
    flight = meta["flights"][label]
    path = EDGES.parent / (label + ".npz")
    if digest(path) != flight["cropped_sha256"]:
        raise ValueError("Changed airborne reference")
    edge = meta["features"][KEY]
    with np.load(path) as data:
        obs, _ = planes.samples(
            data[KEY], edge, planes.LocalGround(Grid(), flight["dataset"])
        )
    along, normal, _, elev = obs.T
    local = np.column_stack(
        (edge["length_m"] / 2 - along, elev - reg["world_origin"][1], normal)
    )
    return local[eligibility(local, reg)]


def run():
    reg = read(HERE / "construction.json")
    _, ids, xyz, good = load_split()
    v = local_xyz(xyz[good & (ids % 5 == 0)], reg)
    held = pool(v[eligibility(v, reg)], 0.10)
    observations = {"withheld_same_capture_tracks": held}
    for label in ["primary_lidar", "evaluation_only_lidar"]:
        observations[label] = airborne(label, reg)
    campus_origin = np.array(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    basis = np.array(reg["world_axes"])
    reports = {k: {} for k in observations}
    projections = {k: {} for k in observations}
    for key, sha in reg["exports"].items():
        asset = ROOT / (key + ".glb")
        if digest(asset) != sha:
            raise ValueError("Unsealed mesh")
        mesh = trimesh.load(asset, force="scene").to_geometry()
        triangles = (mesh.triangles + campus_origin - reg["world_origin"]) @ basis.T
        for label, q in observations.items():
            pred, conflicts = intersect(triangles, q[:, :2])
            projections[label][key] = pred
            reports[label][key] = {
                **statistics(q[:, 2], pred),
                "ambiguous_sites": int(conflicts),
            }
    for label, q in observations.items():
        keep = np.logical_and.reduce(
            [np.isfinite(pred) for pred in projections[label].values()]
        )
        reports[label]["common"] = {
            k: statistics(q[keep, 2], pred[keep])
            for k, pred in projections[label].items()
        }
    report = {
        "input_sha256": digest(HERE / "construction.json"),
        "grades": reports,
        "source_and_scoring_share_sfm_calibration": True,
        "earlier_laser_role": "independent acquisition",
    }
    write(HERE / "results.json", report)
    for name, methods in reports.items():
        print(
            name,
            [
                (k, v["within_5cm"], v["covered"], v["total"], v["mae_covered_m"])
                for k, v in methods.items()
                if k != "common"
            ],
        )


if __name__ == "__main__":
    run()
