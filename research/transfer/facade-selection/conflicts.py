"""Recover unused camera tracks and refine only contradictory neighboring apertures."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box
from select_openings import HERE, ETH, STEREO, cameras, project, core, write_mesh
from plane_sweep import candidate, patch_pixels, corners
from fit import DATA


def add_tracks(prior, initial, boxes, cam, names):
    old = list(initial)
    used = {k: set() for k in names}
    for item in old:
        used[names[0]].add(item["source_index"])
        for k, i in item["peer_box_indices"].items():
            used[k].add(i)
    pics = {}
    for k in names:
        image_file = DATA / "images/dslr_images_undistorted" / k
        if hashlib.sha256(image_file.read_bytes()).hexdigest() != boxes[k]["sha256"]:
            raise ValueError(f"Source image mismatch: {k}")
        im = Image.open(image_file).convert("L")
        im.thumbnail(tuple(boxes[k]["size"]), Image.Resampling.LANCZOS)
        pics[k] = np.asarray(im)
    c, n = np.array(prior["center"]), np.array(prior["normal"])
    attempt = []
    for origin, k in enumerate(names[1:], 1):
        peers = [k] + [p for p in names if p != k]
        for j, row in enumerate(boxes[k]["windows"]):
            if j in used[k]:
                continue
            b = np.array(row["box"])
            px = corners(b)
            patches, values = patch_pixels(pics[k], b)
            rec = {"camera": k, "detection_index": j}
            attempt.append(rec)
            if len(values) < 4:
                rec["status"] = "no_texture"
                continue
            candidates = [
                candidate(
                    c,
                    n,
                    float(t),
                    px,
                    k,
                    peers,
                    cam,
                    boxes,
                    used,
                    pics,
                    patches,
                    values,
                )
                for t in np.linspace(-0.6, 0.6, 41)
            ]
            valid = sorted(
                (r for r in candidates if r is not None),
                key=lambda a: (-a[0], abs(a[1])),
            )
            if not valid:
                rec["status"] = "no_peer_and_texture_consensus"
                continue
            score, d, q, others = valid[0]
            comp = [r[0] for r in valid if abs(r[1] - d) >= 0.15 - 1e-9]
            if comp and score - max(comp) < 0.015:
                rec["status"] = "depth_ambiguous"
                continue
            linked = {
                p: r["peer_index"] for p, r in others.items() if "peer_index" in r
            }
            rec.update(
                status="accepted", source_score=score, depth_offset_m=d, peers=others
            )
            used[k].add(j)
            for p, i in linked.items():
                used[p].add(i)
            old.append(
                {
                    "source_camera": k,
                    "source_index": origin * 1000 + j,
                    "detection_index": j,
                    "peer_box_indices": linked,
                    "width_m": float(np.linalg.norm(q[1] - q[0])),
                    "height_m": float(np.linalg.norm(q[3] - q[0])),
                    "plane_normal": n.tolist(),
                    "corners_m": q.tolist(),
                }
            )
    return old, attempt


def find_conflicts(items, cams, sizes):
    buckets = {}
    for k, c in cams.items():
        frame = box(0, 0, *sizes[k])
        obs = []
        for item in items:
            uv, d = project(c["P"], np.array(item["corners_m"]))
            obs.append(Polygon(uv).intersection(frame) if np.min(d) > 0 else Polygon())
        for i, p in enumerate(obs):
            for j, q in enumerate(obs[:i]):
                a, b = items[i], items[j]
                n = np.array(a["plane_normal"])
                if abs(n @ b["plane_normal"]) < np.cos(np.deg2rad(15)):
                    continue
                if (
                    abs(
                        (
                            np.mean(a["corners_m"], axis=0)
                            - np.mean(b["corners_m"], axis=0)
                        )
                        @ n
                    )
                    > 0.75
                ):
                    continue
                area = min(p.area, q.area)
                if area:
                    frac = p.intersection(q).area / area
                    if frac > 0.05:
                        buckets.setdefault((i, j), {})[k] = frac
    return {key: s for key, s in buckets.items() if len(s) >= 2}


def run(group, mode, *, boxes=None, base=None, locked=None):
    prefix = "" if group == "first" else "opposite-"
    if boxes is None:
        boxes = json.loads((ETH / (prefix + "boxes.json" if prefix else "construction-boxes.json")).read_bytes())
    if base is None:
        base = json.loads((ETH / (prefix + "selective-geometry.json")).read_bytes())
    if locked is None:
        locked = json.loads((STEREO / (group + "-locked.json")).read_bytes())
    names = base["construction_views"]
    cams = cameras(names, {k: boxes[k]["size"] for k in names})
    ls = locked["openings"]
    attempt = []
    if mode == "anyview":
        ls, attempt = add_tracks(base["shared_prior"], ls, boxes, cams, names)
    flags = find_conflicts(ls, cams, {k: boxes[k]["size"] for k in names})
    affected = {i for a in flags for i in a}
    out = []
    tr = []
    for i, item in enumerate(ls):
        if i not in affected:
            out.append(item)
            continue
        det, decision = core(item, names, cams, boxes)
        tr.append({"source_index": item["source_index"], **decision})
        out.append(det if det is not None else item)
    return {
        "construction_views": names,
        "policy": mode,
        "openings": out,
        "grid_repairs": tr,
        "conflict_pairs": [
            {
                "source_ids": [ls[i]["source_index"], ls[j]["source_index"]],
                "source_overlap_fraction": r,
            }
            for (i, j), r in flags.items()
        ],
        "additional_tracks": attempt,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh-dir", type=Path, required=True)
    a = p.parse_args()
    timing = {}
    for g in ["first", "opposite"]:
        for mode in ["conflict", "anyview"]:
            tag = g + "-" + mode
            t = perf_counter()
            out = run(g, mode)
            write_mesh(out, a.mesh_dir / (tag + ".glb"))
            timing[tag] = perf_counter() - t
            (HERE / (tag + ".json")).write_text(
                json.dumps(out, sort_keys=True, indent=1) + "\n"
            )
    (HERE / "followup-timing.json").write_text(json.dumps(timing, indent=1) + "\n")
