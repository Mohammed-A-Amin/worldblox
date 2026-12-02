"""Evaluate frozen exported frames against held-out image corners and registered laser samples."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "eth3d-openings"
sys.path.insert(0, str(PREV))
from fit import DATA, cameras, project
from grade import grade


def projective_points(image, meta):
    obs = meta.get("quads", [])
    labels = []
    for i, quad in enumerate(obs):
        skip = meta.get("ignore_corners", {}).get(str(i), [])
        for j, pt in enumerate(quad):
            if j not in skip:
                labels.append((i, j, pt))
    return np.array([p for i, j, p in labels]), [(i, j) for i, j, p in labels]


def scan_targets(labels, cams, *, station=None):
    # All visible/frustum returns enter this grade. No predicted aperture positions or depth gates are used.
    corner_maps = {}
    pools = {}
    trees = {}
    for name, meta in labels.items():
        xy, indices = projective_points(name, meta)
        if len(xy):
            corner_maps[name] = (xy, indices)
            trees[name] = cKDTree(xy)
            pools[name] = [[] for p in xy]
    folder = DATA / "dslr_scan_eval"
    for model in ET.parse(folder / "scan_alignment.mlp").getroot().findall(".//MLMesh"):
        if station is not None and model.get("filename") != station:
            continue
        path = folder / model.get("filename")
        transform = np.fromstring(model.findtext("MLMatrix44"), sep=" ").reshape(4, 4)
        with path.open("rb") as f:
            header = []
            while True:
                line = f.readline().decode("ascii").strip()
                if not line:
                    raise ValueError("Invalid PLY header")
                header.append(line)
                if line == "end_header":
                    break
            n = int(
                next(x for x in header if x.startswith("element vertex")).split()[-1]
            )
            index = header.index("element vertex " + str(n))
            if header[index + 1 : index + 4] != [
                "property float x",
                "property float y",
                "property float z",
            ] or not header[index + 4].startswith("element "):
                raise ValueError("Expected XYZ-only vertices")
            src = np.memmap(path, mode="r", dtype="<f4", offset=f.tell(), shape=(n, 3))
        for offset in range(0, n, 250000):
            xyz = (
                np.asarray(src[offset : offset + 250000], dtype=float)
                @ transform[:3, :3].T
                + transform[:3, 3]
            )
            for name, tree in trees.items():
                uv, z = project(cams[name]["P"], xyz)
                good = (
                    (z > 0)
                    & (uv[:, 0] >= -2)
                    & (uv[:, 0] <= 1002)
                    & (uv[:, 1] >= -2)
                    & (uv[:, 1] <= 668)
                )
                uv, z = uv[good], z[good]
                d, i = tree.query(uv, distance_upper_bound=1.5)
                hit = np.isfinite(d)
                for j in np.unique(i[hit]):
                    pools[name][j].extend(z[i == j].tolist())
    out = {}
    for name, (xy, indices) in corner_maps.items():
        out[name] = {}
        c = cams[name]
        for p, (i, j), zs in zip(xy, indices, pools[name], strict=True):
            ent = {"returns": len(zs)}
            if len(zs) >= 8:
                q = np.quantile(zs, [0.1, 0.5, 0.9])
                ent["p10_p90_depth_span_m"] = float(q[2] - q[0])
                if q[2] - q[0] <= 0.12:
                    ray = np.linalg.inv(c["K"]) @ np.append(p, 1.0)
                    ent["xyz_m"] = (c["center"] + (c["R"].T @ ray) * q[1]).tolist()
            out[name][str(i) + "," + str(j)] = ent
    return out


def quantiles(data):
    return np.quantile(data, [0.5, 0.9]).tolist() if data else []


def image_labels(name, meta, out):
    if name == "DSC_0303.JPG":
        return PREV / "heldout-0303-labels.json"
    if name == "DSC_0289.JPG":
        return PREV / "heldout-0289-labels.json"
    boxes = []
    for i, p in enumerate(meta.get("quads", [])):
        arr = np.array(p)
        x, y = arr.min(0)
        X, Y = arr.max(0)
        boxes.append(
            {
                "box": [int(x), int(y), int(X), int(Y)],
                "center_probe": arr.mean(0).tolist(),
                "clipped": bool(meta.get("ignore_corners", {}).get(str(i))),
            }
        )
    for x, y, X, Y in meta.get("rectangles", []):
        boxes.append(
            {
                "box": [x, y, X, Y],
                "center_probe": [(x + X) / 2, (y + Y) / 2],
                "clipped": False,
            }
        )
    f = out / (name + "-bbox-labels.json")
    f.write_text(
        json.dumps(
            dict(
                image=name,
                size=[1000, 666],
                audit_polygons=meta["audit_polygons"],
                boxes=boxes,
                solid_probes=meta["solids"],
            ),
            indent=1,
        )
        + "\n"
    )
    return f


def score(group, mode, f, mesh, meta, laser, name, out):
    g = json.loads(f.read_bytes())
    e = grade(g, mesh, image_labels(name, meta, out))
    pixel_errors = []
    world_errors = []
    rows = []
    iou_poly = []
    for i, j in e["one_to_one_pairs_at_iou_0_5"]:
        d = e["entries"][i]
        q = np.array(g["openings"][i]["corners_m"])
        uv = np.array(d["projected_xy"])
        row = {
            "source_window": g["openings"][i]["source_index"],
            "image_box": j,
            "box_iou": d["projection_iou"],
            "scan_perimeter_m": d["distance_to_nearest_laser"],
        }
        if "quads" in meta:
            Q = np.array(meta["quads"][j])
            valid = [
                k
                for k in range(4)
                if k not in meta.get("ignore_corners", {}).get(str(j), [])
            ]
            diffs = np.linalg.norm(uv[valid] - Q[valid], axis=1)
            pixel_errors.extend(diffs.tolist())
            row["corner_px"] = diffs.tolist()
            frame = Polygon([(0, 0), (1000, 0), (1000, 666), (0, 666)])
            p = Polygon(uv).intersection(frame)
            ref = Polygon(Q)
            polyiou = p.intersection(ref).area / p.union(ref).area
            iou_poly.append(polyiou)
            row["corner_polygon_iou"] = polyiou
            per = []
            for k in valid:
                l = laser[name][str(j) + "," + str(k)]
                if "xyz_m" in l:
                    per.append(float(np.linalg.norm(q[k] - l["xyz_m"])))
            world_errors.extend(per)
            row["scan_backed_3d_corner_m"] = per
        rows.append(row)
    return {
        "group": group,
        "mode": mode,
        "test_image": name,
        "accepted_modifications": sum(
            r["status"] == "accepted" for r in g.get("trials", [])
        ),
        "world_openings": len(g["openings"]),
        "matched": len(rows),
        "labeled": e["heldout_reference_boxes"],
        "unmatched_inside_audit": e["unmatched_visible_projected_quads"],
        "outside_audit": e["projections_outside_annotated_region"],
        "solid_probes": [e["solid_control_hits"], e["solid_control_total"]],
        "matched_box_iou_median": float(np.median([r["box_iou"] for r in rows]))
        if rows
        else None,
        "corner_observations": len(pixel_errors),
        "corner_image_px_median_p90": quantiles(pixel_errors),
        "corner_polygon_iou_median_p90": quantiles(iou_poly),
        "scan_supported_corresponding_corners": len(world_errors),
        "scan_supported_corner_m_median_p90": quantiles(world_errors),
        "entries": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--previous-mesh-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--laser", type=Path, required=True)
    a = p.parse_args()
    labels = json.loads((HERE / "heldout-corners.json").read_bytes())
    labels.pop("provenance")
    cams = cameras(list(labels), {k: [1000, 666] for k in labels})
    scans = scan_targets(labels, cams)
    a.laser.write_text(json.dumps(scans, indent=1, sort_keys=True) + "\n")
    scores = []
    for group, names, prefix in [
        ("first", ["DSC_0287.JPG", "DSC_0289.JPG"], ""),
        ("opposite", ["DSC_0303.JPG", "DSC_0306.JPG"], "opposite-"),
    ]:
        for m in ["baseline", "locked", "free"]:
            f = (
                (PREV / (prefix + "selective-geometry.json"))
                if m == "baseline"
                else (HERE / (group + "-" + m + ".json"))
            )
            mesh = (
                a.previous_mesh_dir / (prefix + "selective.glb")
                if m == "baseline"
                else (a.out_dir / (group + "-" + m + ".glb"))
            )
            for name in names:
                row = score(
                    group, m, f, mesh, labels.get(name, {}), scans, name, a.out_dir
                )
                scores.append(row)
                print(
                    group,
                    m,
                    name,
                    row["matched"],
                    row["labeled"],
                    row["corner_image_px_median_p90"],
                    row["scan_supported_corner_m_median_p90"],
                    flush=True,
                )
    a.output.write_text(json.dumps(scores, sort_keys=True, indent=1) + "\n")
