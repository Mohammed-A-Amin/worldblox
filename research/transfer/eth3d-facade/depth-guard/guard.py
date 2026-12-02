"""Check reference rays and already-associated peer observations against a local surveyed wall."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from shapely.geometry import Polygon, box

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scene import BUILD, SOURCE, bind_geometry, sha, write

fit, _ = bind_geometry()
sys.path.insert(0, str(HERE.parents[1] / "facade-view-coverage"))
from survey import coarse_cells

PARENT = Path("build/facade-view-coverage")
OUT = BUILD / "depth-guard"


def local_planes(points, relative):
    rng = np.random.default_rng(41)
    remaining = np.arange(len(points))
    result = []
    for _ in range(3):
        if len(remaining) < 10:
            break
        xy = points[remaining, :2]
        pairs = rng.integers(len(xy), size=(400, 2))
        edge = xy[pairs[:, 1]] - xy[pairs[:, 0]]
        lengths = np.linalg.norm(edge, axis=1)
        valid = lengths >= 0.4
        if not valid.any():
            break
        normals = edge[valid][:, [1, 0]] * [1, -1] / lengths[valid, None]
        distances = abs(xy @ normals.T - (xy[pairs[valid, 0]] * normals).sum(axis=1))
        mask = distances <= 0.12
        votes = mask.sum(axis=0)
        inliers = remaining[mask[:, votes.argmax()]]
        if len(inliers) < 10:
            break
        center = points[inliers].mean(axis=0)
        _, _, vt = np.linalg.svd(points[inliers, :2] - center[:2], full_matrices=False)
        normal = np.r_[vt[-1], 0.0]
        residual = abs((points - center) @ normal)
        member = remaining[residual[remaining] <= 0.12]
        remaining = remaining[residual[remaining] > 0.20]
        if len(member) < 10 or len(member) < 0.5 * len(points):
            continue
        rel = relative[member]
        sides = sum(
            [
                bool((rel[:, ax] * sign >= 0.38).any())
                for ax in (0, 1)
                for sign in (-1, 1)
            ]
        )
        if sides >= 3 and (np.ptp(rel, axis=0) >= 0.60).all():
            result.append((len(member), normal, center))
    return sorted(result, key=lambda row: -row[0])


def evaluate(opening, cloud, cams, obs, source):
    old = np.array(opening["corners_m"])
    source_cam = cams[source]
    pix, olddepth = fit.project(source_cam["P"], old)
    uv, depth = fit.project(source_cam["P"], cloud)
    lo, hi = pix.min(0), pix.max(0)
    relative = (uv - (lo + hi) / 2) / (hi - lo)
    rim = np.max(abs(relative), axis=1)
    mask = (
        (depth > 0)
        & (abs(depth - olddepth.mean()) <= 4)
        & (rim >= 0.38)
        & (rim <= 0.85)
    )
    rec = {"ring_cells": int(mask.sum()), "status": "insufficient_unique_wall_support"}
    options = local_planes(cloud[mask], relative[mask])
    if not options:
        return rec, None
    npoints, n, c = options[0]
    q = fit.lift(pix, source_cam, n, c)
    if q is None:
        return rec, None
    rec.update(supported_cells=npoints, normal=n.tolist(), support_center_m=c.tolist())
    for count, on, oc in options[1:]:
        alt = fit.lift(pix, source_cam, on, oc)
        if (
            count >= 0.80 * npoints
            and alt is not None
            and np.linalg.norm(alt.mean(0) - q.mean(0)) > 0.30
        ):
            rec["status"] = "competing_wall_depths"
            return rec, None
    distance = float(np.median(abs((old - c) @ n)))
    shift = float(np.max(np.linalg.norm(old - q, axis=1)))
    rec.update(old_corner_median_perpendicular_m=distance, largest_corner_shift_m=shift)
    if distance <= 0.25:
        rec["status"] = "already_close"
        return rec, None
    if shift > 2:
        rec["status"] = "excessive_shift"
        return rec, None
    scores = {}
    for name, index in opening["peer_box_indices"].items():
        px, z = fit.project(cams[name]["P"], q)
        if min(z) <= 0:
            continue
        poly = Polygon(px).buffer(0)
        visible = poly.intersection(box(0, 0, *obs[name]["size"]))
        if not poly.area or visible.area < 0.40 * poly.area:
            continue
        peer = box(*obs[name]["windows"][index]["box"])
        scores[name] = visible.intersection(peer).area / visible.union(peer).area
    rec["peer_iou"] = scores
    if not scores or min(scores.values()) < 0.42:
        rec["status"] = "lost_peer_support"
        return rec, None
    rec["status"] = "flagged"
    return rec, {
        **opening,
        "corners_m": q.tolist(),
        "plane_normal": n.tolist(),
        "width_m": float(np.linalg.norm(q[1] - q[0])),
        "height_m": float(np.linalg.norm(q[3] - q[0])),
    }


def main(region="facade"):
    source = SOURCE if region == "facade" else Path("build/eth3d-courtyard/courtyard")
    fit.DATA, fit.CAL = source, source / "dslr_calibration_undistorted"
    folder = OUT if region == "facade" else OUT / "courtyard"
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    cloud, station = coarse_cells(source / "dslr_scan_eval")
    scan_time = perf_counter() - start
    seal = {
        "station": station,
        "protocol_sha256": sha(HERE / "PROTOCOL.md"),
        "groups": {},
    }
    timing = {"coarsen_s": scan_time}
    groups = ("a", "b") if region == "facade" else ("anchor307", "anchor308")
    if region == "courtyard":
        seal["transfer_protocol_sha256"] = sha(HERE / "TRANSFER.md")
    for group in groups:
        start = perf_counter()
        parent = PARENT / f"survey-{region}-{group}-local.json"
        model = json.loads(parent.read_bytes())
        assert sha(parent.with_suffix(".glb")) == model["mesh_sha256"]
        boxfile = (
            HERE.parent / f"{group}-construction.json"
            if region == "facade"
            else PARENT / f"{group}-boxes.json"
        )
        obs = json.loads(boxfile.read_bytes())
        names = model["construction_views"]
        cams = fit.cameras(names, {k: obs[k]["size"] for k in names})
        replacements = []
        decisions = []
        for i, o in enumerate(model["openings"]):
            decision, proposal = evaluate(
                o, cloud, cams, obs, o.get("source_camera", names[0])
            )
            decisions.append({"parent_index": i, **decision})
            replacements.append(proposal)
        candidate = {}
        for arm in ("keep", "drop", "correct"):
            openings = []
            parent_ids = []
            for i, (old, new) in enumerate(
                zip(model["openings"], replacements, strict=True)
            ):
                if arm == "drop" and new is not None:
                    continue
                openings.append(new if arm == "correct" and new is not None else old)
                parent_ids.append(i)
            output = {
                "construction_views": names,
                "openings": openings,
                "parent_indices": parent_ids,
                "parent_sha256": sha(parent),
            }
            glb = folder / f"{group}-{arm}.glb"
            fit.write_mesh(output, glb)
            if arm == "keep":
                assert output["mesh_sha256"] == model["mesh_sha256"]
            write(glb.with_suffix(".json"), output)
            candidate[arm] = {
                "json_sha256": sha(glb.with_suffix(".json")),
                "mesh_sha256": sha(glb),
                "quads": len(openings),
            }
        seal["groups"][group] = {
            "parent_hash": sha(parent),
            "decisions": decisions,
            "arms": candidate,
        }
        timing[group] = perf_counter() - start
        print(
            group,
            len(decisions),
            [i for i, r in enumerate(replacements) if r is not None],
            flush=True,
        )
    prefix = "" if region == "facade" else "courtyard-"
    write(HERE / f"{prefix}seal.json", seal)
    write(HERE / f"{prefix}timing.json", timing)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=("facade", "courtyard"), default="facade")
    main(parser.parse_args().region)
