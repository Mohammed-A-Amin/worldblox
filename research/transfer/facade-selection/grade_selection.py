"""Reproject actual candidate GLBs; grade window instances, real wall area, and measured corners."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Polygon, box, Point
from shapely.ops import unary_union
from scipy.optimize import linear_sum_assignment
from select_openings import ETH, HERE, STEREO, cameras, project
from fit import SOURCE_TO_GLTF


def metrics(vals):
    return np.quantile(vals, [0.5, 0.9]).tolist() if len(vals) else []


def ref_data(name, aid, landmarks):
    if "boxes" in aid:
        return {
            "boxes": [box(*v) for v in aid["boxes"]],
            "scope": Polygon(aid["audit"]),
            "probes": [],
        }
    key = name.removeprefix("DSC_").removesuffix(".JPG")
    p = ETH / f"heldout-{key}-labels.json"
    if p.exists():
        old = json.loads(p.read_bytes())
        scope = (
            unary_union([Polygon(r) for r in old["audit_polygons"]])
            if old.get("audit_polygons")
            else box(0, 0, 1000, 666)
        )
        return {
            "boxes": [box(*v["box"]) for v in old["boxes"]],
            "scope": scope,
            "probes": old["solid_probes"],
        }
    corners = landmarks[name]
    return {
        "boxes": [box(*Polygon(v).bounds) for v in corners["quads"]],
        "scope": unary_union([Polygon(v) for v in corners["audit_polygons"]]),
        "probes": corners["solids"],
    }


def run(group, mode, name, meshpath, areas, landmarks, scan, *, geometry=None):
    g = geometry if geometry is not None else json.loads((HERE / (group + "-" + mode + ".json")).read_bytes())
    w, h = 1000, 666
    c = cameras([name], {name: [w, h]})[name]
    reference = ref_data(name, areas.get(name, {}), landmarks)
    gt = reference["boxes"]
    scope = reference["scope"]
    frame = box(0, 0, w, h)
    obs = []
    quads = []
    uvs = []
    in_scope = []
    if g["openings"]:
        assert hashlib.sha256(meshpath.read_bytes()).hexdigest() == g["mesh_sha256"]
        scene = trimesh.load(meshpath, force="scene", process=False)
    for i, o in enumerate(g["openings"]):
        trans, key = scene.graph[f"opening_{i}"]
        q = (
            trimesh.transform_points(scene.geometry[key].vertices, trans)
            @ SOURCE_TO_GLTF
        )
        if not np.allclose(q, o["corners_m"], atol=2e-6, rtol=0):
            raise ValueError("wrong scored GLB")
        uv, d = project(c["P"], q)
        p = Polygon(uv).intersection(frame) if min(d) > 0 else Polygon()
        obs.append(p)
        quads.append(q)
        uvs.append(uv)
        in_scope.append(not p.is_empty and scope.covers(p.centroid))
    iou = np.array(
        [[p.intersection(t).area / p.union(t).area for t in gt] for p in obs]
    ).reshape(len(obs), len(gt))
    good = (iou >= 0.5) & np.array(in_scope, dtype=bool)[:, None]
    ri, ci = linear_sum_assignment(-(good * (1 + min(iou.shape) + iou)))
    pairs = [(i, j) for i, j in zip(ri, ci, strict=True) if good[i, j]]
    footprint = unary_union(obs)
    neg = [Polygon(v) for v in areas.get(name, {}).get("solids", [])]
    neg_area = unary_union(neg)
    spill = footprint.intersection(neg_area).area
    disputed = areas.get(name, {}).get("disputed")
    signed = []
    marked_poly = landmarks.get(name, {}).get("quads", [])
    if disputed:
        pt = Point(disputed)
        for i, p in enumerate(obs):
            if p.covers(pt):
                item = {
                    "generator_source_index": g["openings"][i]["source_index"],
                    "projected_probe_inside_distance_px": pt.distance(p.boundary),
                }
                match = next((j for a, j in pairs if a == i), None)
                item["matched_real_opening"] = None if match is None else int(match)
                if match is not None and marked_poly:
                    item["probe_distance_to_marked_glazing_px"] = pt.distance(
                        Polygon(marked_poly[match])
                    )
                signed.append(item)
    px = []
    metres = []
    for i, j in pairs:
        if not marked_poly:
            continue
        marks = np.asarray(marked_poly[j])
        valid = [
            k
            for k in range(4)
            if k not in landmarks[name].get("ignore_corners", {}).get(str(j), [])
        ]
        px.extend(np.linalg.norm(uvs[i][valid] - marks[valid], axis=1).tolist())
        for k in valid:
            xyz = scan[name][f"{j},{k}"].get("xyz_m")
            if xyz is not None:
                metres.append(np.linalg.norm(quads[i][k] - xyz))
    return {
        "surface": group,
        "mode": mode,
        "camera": name,
        "positive_boxes": len(gt),
        "emitted_quads": len(obs),
        "matched_boxes": len(pairs),
        "unmatched_inside_audit": int(sum(in_scope)) - len(pairs),
        "projected_outside_audit": len(obs) - sum(in_scope),
        "missed_boxes": len(gt) - len(pairs),
        "pairs": [[int(i), int(j)] for i, j in pairs],
        "matched_iou_median_p90": metrics([iou[i, j] for i, j in pairs]),
        "negative_polygons": len(neg),
        "negative_polygons_hit_gt4px2": sum(
            p.intersection(footprint).area > 4 for p in neg
        ),
        "total_labeled_solid_px2": neg_area.area,
        "covered_labeled_solid_px2": spill,
        "per_area_spill_px2": [p.intersection(footprint).area for p in neg],
        "all_old_solid_probe_hits": [
            sum(footprint.covers(Point(x)) for x in reference["probes"]),
            len(reference["probes"]),
        ],
        "disputed_probe": disputed,
        "disputed_coverage": signed,
        "matched_image_corners": len(px),
        "image_corner_error_med_p90_px": metrics(px),
        "matched_scan_backed_corners": len(metres),
        "scan_backed_corner_error_med_p90_m": metrics(metres),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meshes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    areas = json.loads((HERE / "evaluation-areas.json").read_bytes())
    landmarks = json.loads((STEREO / "heldout-corners.json").read_bytes())
    scan = json.loads((STEREO / "scan-corners.json").read_bytes())
    outcomes = []
    for group, views in [
        ("first", ["DSC_0293.JPG", "DSC_0291.JPG", "DSC_0289.JPG"]),
        (
            "opposite",
            [
                "DSC_0321.JPG",
                "DSC_0307.JPG",
                "DSC_0300.JPG",
                "DSC_0301.JPG",
                "DSC_0303.JPG",
                "DSC_0306.JPG",
            ],
        ),
    ]:
        for mode in [
            "blank",
            "single",
            "single-b",
            "single-c",
            "consensus",
            "noedit",
            "fixed",
            "core",
            "conflict",
            "anyview",
        ]:
            for name in views:
                outcomes.append(
                    run(
                        group,
                        mode,
                        name,
                        a.meshes / (group + "-" + mode + ".glb"),
                        areas,
                        landmarks,
                        scan,
                    )
                )
    a.output.write_text(json.dumps(outcomes, indent=1, sort_keys=True) + "\n")
