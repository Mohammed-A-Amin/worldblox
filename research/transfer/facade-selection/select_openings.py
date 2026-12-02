"""Compare source-only, multiview and interior support geometry on fixed real camera groups."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
ETH = HERE.parent / "eth3d-openings"
STEREO = HERE.parent / "facade-stereo"
sys.path.insert(0, str(ETH))
from fit import cameras, project, lift, write_mesh
from plane_sweep import corners


def sample(quad, x, y):
    x = np.asarray(x)[..., None]
    y = np.asarray(y)[..., None]
    return (1 - y) * ((1 - x) * quad[0] + x * quad[1]) + y * (
        (1 - x) * quad[3] + x * quad[2]
    )


def rectangle_inside(support):
    # Each possible top/bottom row containing the center contributes the widest contiguous run through center.
    n = len(support)
    c = n // 2
    best = None
    if not support[c, c]:
        return None
    for y0 in range(c + 1):
        valid = np.all(support[y0 : c + 1], axis=0)
        for y1 in range(c, n):
            valid &= support[y1]
            if not valid[c]:
                break
            left = np.flatnonzero(~valid[:c])
            right = np.flatnonzero(~valid[c + 1 :])
            x0 = left[-1] + 1 if len(left) else 0
            x1 = c + right[0] if len(right) else n - 1
            area = (x1 - x0) * (y1 - y0)
            option = (
                int(area),
                -abs(x1 + x0 - 2 * c) - abs(y0 + y1 - 2 * c),
                [int(x0), int(y0), int(x1), int(y1)],
            )
            if best is None or option > best:
                best = option
    return None if best is None else np.array(best[-1]) / (n - 1)


def core(original, names, cam, boxes):
    q = np.array(original["corners_m"])
    size = 41
    xx, yy = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    pt = sample(q, xx.ravel(), yy.ravel())
    matches = {
        original.get("source_camera", names[0]): original.get(
            "detection_index", original["source_index"]
        ),
        **original["peer_box_indices"],
    }
    eligible = np.zeros(len(pt), dtype=int)
    positive = eligible.copy()
    for k, i in matches.items():
        uv, z = project(cam[k]["P"], pt)
        w, h = boxes[k]["size"]
        visible = (z > 0) & ((uv >= [0, 0]) & (uv <= [w, h])).all(1)
        l, t, r, b = boxes[k]["windows"][i]["box"]
        confirmed = visible & ((uv >= [l - 1, t - 1]) & (uv <= [r + 1, b + 1])).all(1)
        eligible += visible
        positive += confirmed
    supported = ((eligible == positive) & (positive >= 2)).reshape(size, size)
    limits = rectangle_inside(supported)
    receipt = {
        "positive_point_fraction": float(supported.mean()),
        "world_grid_points": len(pt),
        "linked_camera_count": len(matches),
    }
    if limits is None:
        return None, {**receipt, "status": "center_unconfirmed"}
    l, t, r, b = limits
    receipt["normalized_bounds"] = limits.tolist()
    if min(r - l, b - t) < 0.70 - 1e-9 or (r - l) * (b - t) < 0.60:
        return None, {**receipt, "status": "insufficient_supported_area"}
    new = sample(q, [l, r, r, l], [t, t, b, b])
    return {
        **original,
        "corners_m": new.tolist(),
        "width_m": float(np.linalg.norm(new[1] - new[0])),
        "height_m": float(np.linalg.norm(new[3] - new[0])),
    }, {**receipt, "status": "retained"}


def run(group, mode):
    prefix = "" if group == "first" else "opposite-"
    boxes = json.loads(
        (
            ETH / (prefix + "boxes.json" if prefix else "construction-boxes.json")
        ).read_bytes()
    )
    base = json.loads((ETH / (prefix + "selective-geometry.json")).read_bytes())
    locked = json.loads((STEREO / (group + "-locked.json")).read_bytes())
    names = base["construction_views"]
    cam = cameras(names, {k: boxes[k]["size"] for k in names})
    out = {"construction_views": names, "policy": mode, "openings": [], "trials": []}
    if mode in ("single", "single-b", "single-c"):
        source = names[{"single": 0, "single-b": 1, "single-c": 2}[mode]]
        out["source_camera"] = source
        prior = base["shared_prior"]
        n = np.array(prior["normal"])
        center = np.array(prior["center"])
        for i, det in enumerate(boxes[source]["windows"]):
            q = lift(corners(det["box"]), cam[source], n, center)
            if q is None:
                continue
            out["openings"].append(
                {
                    "source_index": i,
                    "corners_m": q.tolist(),
                    "plane_normal": n.tolist(),
                    "width_m": float(np.linalg.norm(q[1] - q[0])),
                    "height_m": float(np.linalg.norm(q[3] - q[0])),
                }
            )
    elif mode == "consensus":
        out["openings"] = json.loads(
            (ETH / (prefix + "shared-visible-geometry.json")).read_bytes()
        )["openings"]
    elif mode == "noedit":
        out["openings"] = base["openings"]
    elif mode == "fixed":
        out["openings"] = locked["openings"]
    elif mode == "core":
        for item in locked["openings"]:
            row, tr = core(item, names, cam, boxes)
            out["trials"].append({"source_index": item["source_index"], **tr})
            if row is not None:
                out["openings"].append(row)
    elif mode != "blank":
        raise ValueError(mode)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mesh-dir", type=Path, required=True)
    a = p.parse_args()
    timing = {}
    for group in ["first", "opposite"]:
        for mode in [
            "blank",
            "single",
            "single-b",
            "single-c",
            "consensus",
            "noedit",
            "fixed",
            "core",
        ]:
            tag = group + "-" + mode
            start = perf_counter()
            out = run(group, mode)
            write_mesh(out, a.mesh_dir / (tag + ".glb"))
            timing[tag] = perf_counter() - start
            (a.output_dir / (tag + ".json")).write_text(
                json.dumps(out, indent=1, sort_keys=True) + "\n"
            )
    (a.output_dir / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
