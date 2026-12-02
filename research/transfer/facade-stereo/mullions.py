"""Find narrow continuous frame strips seen in multiple rectified construction images."""

import argparse
import json
from pathlib import Path
import numpy as np
import cv2
import trimesh
from PIL import Image
from scipy.signal import find_peaks
from fit_stereo import HERE, PREVIOUS, cameras, DATA, project
from fit import SOURCE_TO_GLTF

N = 192


def profiles(im, valid):
    proposals = []
    for axis in (0, 1):
        # Matrix rows are sample positions along the long direction; columns contain candidate stations.
        a = im if axis == 0 else im.T
        mask = valid if axis == 0 else valid.T
        a = a[19:173].astype(float)
        mask = mask[19:173]
        evidence = np.zeros(N)
        width = np.zeros(N, dtype=int)
        for x in range(23, 169):
            for thickness in (2, 4, 6, 8, 10, 12, 14):
                lo = x - thickness // 2
                hi = x + thickness // 2
                good = mask[:, lo - 3] & mask[:, hi + 3]
                if good.mean() < 0.75:
                    continue
                core = a[:, lo : hi + 1].mean(1)
                left = a[:, lo - 4 : lo - 1].mean(1) - core
                right = a[:, hi + 2 : hi + 5].mean(1) - core
                for sign in (1, -1):
                    contrast = np.minimum(sign * left, sign * right)
                    support = (contrast >= 4) & good
                    if (
                        min(support[:77].mean(), support[77:].mean()) < 0.35
                        or support.mean() < 0.38
                    ):
                        continue
                    score = (
                        support.mean() + np.mean(np.clip(contrast[good], 0, 35)) / 70
                    )
                    if score > evidence[x]:
                        evidence[x] = score
                        width[x] = thickness
        peaks, _ = find_peaks(
            evidence, distance=round(0.07 * N), height=0.38, prominence=0.06
        )
        for x in peaks:
            proposals.append(
                {
                    "axis": axis,
                    "t": float(x / (N - 1)),
                    "width": float(width[x] / (N - 1)),
                    "score": float(evidence[x]),
                }
            )
    return proposals


def stripe_points(q, axis, t, width):
    # Bilinear interpolation reaches the recorded corners. The limited long span excludes unsupported end details.
    def at(x, y):
        return (1 - y) * ((1 - x) * q[0] + x * q[1]) + y * ((1 - x) * q[3] + x * q[2])

    pts = [
        (t - width / 2, 0.10),
        (t + width / 2, 0.10),
        (t + width / 2, 0.90),
        (t - width / 2, 0.90),
    ]
    return np.array([at(x, y) if axis == 0 else at(y, x) for x, y in pts])


def compile_group(group):
    prefix = "opposite-" if group == "opposite" else ""
    geo = json.loads((HERE / (group + "-locked.json")).read_bytes())
    boxes = json.loads(
        (
            PREVIOUS / (prefix + "boxes.json" if prefix else "construction-boxes.json")
        ).read_bytes()
    )
    names = geo["construction_views"]
    cams = cameras(names, {k: boxes[k]["size"] for k in names})
    images = {}
    for k in names:
        im = Image.open(DATA / "images/dslr_images_undistorted" / k).convert("L")
        im.thumbnail(tuple(boxes[k]["size"]), Image.Resampling.LANCZOS)
        images[k] = np.array(im)
    dst = np.array([[0, 0], [N - 1, 0], [N - 1, N - 1], [0, N - 1]], dtype=np.float32)
    out = []
    for opening in geo["openings"]:
        q = np.array(opening["corners_m"])
        observed = []
        for k in [names[0], *opening["peer_box_indices"]]:
            uv, z = project(cams[k]["P"], q)
            if z.min() <= 0:
                continue
            H = cv2.getPerspectiveTransform(uv.astype("f4"), dst)
            im = images[k]
            r = cv2.warpPerspective(im, H, (N, N))
            valid = (
                cv2.warpPerspective(np.full(im.shape, 255, dtype="uint8"), H, (N, N))
                > 254
            )
            for det in profiles(r, valid):
                observed.append({"camera": k, **det})
        used = set()
        stripes = []
        for i in sorted(range(len(observed)), key=lambda j: -observed[j]["score"]):
            if i in used:
                continue
            p = observed[i]
            peers = {p["camera"]: i}
            for camera in names:
                if camera == p["camera"]:
                    continue
                pool = [
                    j
                    for j, r in enumerate(observed)
                    if j not in used
                    and r["camera"] == camera
                    and r["axis"] == p["axis"]
                    and abs(r["t"] - p["t"]) <= 0.04
                ]
                if pool:
                    peers[camera] = min(
                        pool, key=lambda j: abs(observed[j]["t"] - p["t"])
                    )
            if len(peers) < 2:
                continue
            used.update(peers.values())
            t = np.median([observed[j]["t"] for j in peers.values()])
            width = np.median([observed[j]["width"] for j in peers.values()])
            corners = stripe_points(q, p["axis"], t, width)
            stripes.append(
                {
                    "axis": p["axis"],
                    "t": float(t),
                    "normalized_width": float(width),
                    "corners_m": corners.tolist(),
                    "initial_views": list(peers),
                    "stripe_width_m": float(np.linalg.norm(corners[0] - corners[1])),
                }
            )
        out.append(
            {
                "source_window": opening["source_index"],
                "proposal_count": len(observed),
                "proposals": observed,
                "stripes": stripes,
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=["first", "opposite"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mesh", type=Path, required=True)
    args = p.parse_args()
    result = compile_group(args.group)
    scene = trimesh.Scene()
    for row in result:
        for i, s in enumerate(row["stripes"]):
            pts = np.array(s["corners_m"]) @ SOURCE_TO_GLTF.T
            mesh = trimesh.Trimesh(pts, [[0, 1, 2], [0, 2, 3]], process=False)
            mesh.visual = trimesh.visual.texture.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(doubleSided=True)
            )
            scene.add_geometry(
                mesh,
                node_name=f"window_{row['source_window']}_strip_{i}",
                geom_name=f"window_{row['source_window']}_strip_{i}",
            )
    if scene.geometry:
        args.mesh.write_bytes(scene.export(file_type="glb"))
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
