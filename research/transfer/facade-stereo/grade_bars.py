"""Score exported full-span frame strips against independent normalized fourth-camera measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import trimesh
from mullions import HERE, stripe_points
from fit import cameras, project, SOURCE_TO_GLTF


def score_camera(name, truth, apertures, labels, rows, meshes, method):
    cam = cameras([name], {name: [1000, 666]})[name]
    assigned = {
        e["source_window"]: e["image_box"] for e in rows if e["image_box"] in truth
    }
    outcomes = []
    total_candidates = 0
    outside = 0
    tp = 0
    for k, opening in apertures.items():
        known = k in assigned
        q = np.array(opening["corners_m"])
        strips = (
            meshes.get(k, [])
            if method == "triangulated-host-observed-strips"
            else [stripe_points(q, i, 0.5, 0.03) for i in (0, 1)]
        )
        if not known:
            outside += len(strips)
            continue
        obj = assigned[k]
        ref = np.float32(labels[obj])
        norm = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        H = cv2.getPerspectiveTransform(ref, norm)
        spans = [
            np.mean([np.linalg.norm(ref[0] - ref[1]), np.linalg.norm(ref[2] - ref[3])]),
            np.mean([np.linalg.norm(ref[0] - ref[3]), np.linalg.norm(ref[1] - ref[2])]),
        ]
        dists = {0: [], 1: []}
        for geom in strips:
            projected, z = project(cam["P"], geom)
            if np.min(z) <= 0:
                continue
            centers = np.array(
                [(projected[0] + projected[1]) / 2, (projected[2] + projected[3]) / 2]
            )
            rect = cv2.perspectiveTransform(centers[None], H)[0]
            direction = rect[1] - rect[0]
            axis = 0 if abs(direction[1]) >= abs(direction[0]) else 1
            angle = float(
                np.rad2deg(np.arctan2(abs(direction[axis]), abs(direction[1 - axis])))
            )
            station = rect[:, axis].mean()
            delta = abs(station - truth[obj][axis])
            signed_px = float(delta * spans[axis])
            if angle <= 12 and signed_px <= max(3, 0.04 * spans[axis]):
                dists[axis].append(signed_px)
        true = int(bool(dists[0])) + int(bool(dists[1]))
        tp += true
        total_candidates += len(strips)
        outcomes.append(
            {
                "source_window": k,
                "heldout_window": obj,
                "emitted_in_scored_window": len(strips),
                "matched_axes": [axis for axis in [0, 1] if dists[axis]],
                "matched_normal_errors_px": [min(v) for v in dists.values() if v],
            }
        )
    return {
        "camera": name,
        "method": method,
        "labeled_windows": len(truth),
        "labeled_strips": 2 * len(truth),
        "host_windows_represented": len(assigned),
        "matched_strips": tp,
        "extra_strips_in_labeled_windows": total_candidates - tp,
        "unmatched_reference_strips": len(truth) * 2 - tp,
        "emissions_on_unrated_hosts": outside,
        "observations": outcomes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-bars", type=Path, default=HERE / "opposite-bars.json")
    a = p.parse_args()
    refs = json.loads((HERE / "mullion-labels.json").read_bytes())
    corners = json.loads((HERE / "heldout-corners.json").read_bytes())
    fits = json.loads((HERE / "opposite-locked.json").read_bytes())
    host = {o["source_index"]: o for o in fits["openings"]}
    sp = json.loads(a.source_bars.read_bytes())
    scene = trimesh.load(a.mesh, force="scene", process=False)
    strips = {}
    for row in sp:
        found = []
        for i, det in enumerate(row["stripes"]):
            trans, key = scene.graph[f"window_{row['source_window']}_strip_{i}"]
            q = (
                trimesh.transform_points(scene.geometry[key].vertices, trans)
                @ SOURCE_TO_GLTF
            )
            if not np.allclose(q, det["corners_m"], atol=2e-6, rtol=0):
                raise RuntimeError("Exported strip disagrees with its source receipt")
            found.append(q)
        strips[row["source_window"]] = found
    ev = json.loads((HERE / "evaluation.json").read_bytes())
    row_results = []
    for image in ["DSC_0303.JPG", "DSC_0306.JPG"]:
        measured = next(
            r for r in ev if r["mode"] == "locked" and r["test_image"] == image
        )["entries"]
        truth = {int(i): v for i, v in refs[image].items()}
        for mode in ("center-cross-control", "triangulated-host-observed-strips"):
            row_results.append(
                score_camera(
                    image,
                    truth,
                    host,
                    corners[image]["quads"],
                    measured,
                    strips,
                    mode,
                )
            )
    a.output.write_text(
        json.dumps(
            {
                "mesh_sha256": hashlib.sha256(a.mesh.read_bytes()).hexdigest(),
                "total_emitted_strips": sum(map(len, strips.values())),
                "results": row_results,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
