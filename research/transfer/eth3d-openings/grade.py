"""Grade frozen mesh against a separately marked photograph and geotransformed laser scans."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from fit import DATA, HERE, SOURCE_TO_GLTF, cameras, project
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union


def laser_neighborhood(bounds, *, station=None):
    folder = DATA / "dslr_scan_eval"
    out = []
    receipts = []
    scan_count = 0
    for model in ET.parse(folder / "scan_alignment.mlp").getroot().findall(".//MLMesh"):
        if station is not None and model.get("filename") != station:
            continue
        p = folder / model.get("filename")
        trans = np.fromstring(model.findtext("MLMatrix44"), sep=" ").reshape(4, 4)
        with p.open("rb") as f:
            header = []
            while True:
                l = f.readline().decode("ascii").strip()
                header.append(l)
                if l == "end_header":
                    break
                if not l:
                    raise ValueError("Malformed PLY header")
            n = int(
                next(l for l in header if l.startswith("element vertex ")).split()[-1]
            )
            idx = header.index(f"element vertex {n}")
            assert header[idx + 1 : idx + 4] == [
                "property float x",
                "property float y",
                "property float z",
            ]
            assert (
                header[idx + 4].startswith("element ")
                and "format binary_little_endian 1.0" in header
            )
            pts = np.memmap(p, dtype="<f4", mode="r", offset=f.tell(), shape=(n, 3))
        scan_count += n
        for start in range(0, n, 250000):
            v = (
                np.asarray(pts[start : start + 250000], dtype=float) @ trans[:3, :3].T
                + trans[:3, 3]
            )
            mask = ((v >= bounds[0]) & (v <= bounds[1])).all(1)
            if mask.any():
                out.append(v[mask])
        with p.open("rb") as scan_file:
            digest = hashlib.file_digest(scan_file, "sha256").hexdigest()
        receipts.append(
            {
                "name": p.name,
                "sha256": digest,
                "vertices": n,
            }
        )
    if not out:
        raise ValueError("No independent scan points near the fixed candidate")
    pts = np.concatenate(out)
    return cKDTree(pts), {
        "files": receipts,
        "registered_scan_points": scan_count,
        "neighborhood_points": len(pts),
    }


def nearest_stats(tree, xyz):
    d, _ = tree.query(xyz)
    return {
        "median_m": float(np.median(d)),
        "p90_m": float(np.quantile(d, 0.90)),
        "within_0_1m_fraction": float((d <= 0.1).mean()),
    }


def grade(geometry, meshpath, labels_path, *, station=None):
    assert (
        hashlib.sha256(meshpath.read_bytes()).hexdigest() == geometry["mesh_sha256"]
    ), "candidate GLB mismatch"
    scene = trimesh.load(meshpath, force="scene", process=False)
    ref = json.loads(labels_path.read_bytes())
    cam = cameras([ref["image"]], {ref["image"]: ref["size"]})[ref["image"]]
    assert ref["image"] not in geometry["construction_views"]
    gt = [box(*g["box"]) for g in ref["boxes"]]
    w, h = ref["size"]
    frame = box(0, 0, w, h)
    audit_regions = [Polygon(vertices) for vertices in ref.get("audit_polygons", [])]
    audit = unary_union(audit_regions) if audit_regions else frame
    quads = []
    for i, o in enumerate(geometry["openings"]):
        trans, geom = scene.graph[f"opening_{i}"]
        quad = (
            trimesh.transform_points(scene.geometry[geom].vertices, trans)
            @ SOURCE_TO_GLTF
        )
        if not np.allclose(quad, o["corners_m"], atol=2e-6, rtol=0):
            raise ValueError("Export geometry mismatch")
        quads.append(quad)
    flat = np.concatenate(quads)
    tree, scan = laser_neighborhood([flat.min(0) - 2.5, flat.max(0) + 2.5], station=station)
    rows = []
    image_polygons = []
    for i, q in enumerate(quads):
        uv, d = project(cam["P"], q)
        assert d.min() > 0
        image = Polygon(uv).intersection(frame)
        overlaps = [image.intersection(p).area / image.union(p).area for p in gt]
        best = int(np.argmax(overlaps))
        in_scope = not image.is_empty and audit.covers(image.centroid)
        offset = (
            image.centroid.distance(gt[best].centroid) if not image.is_empty else None
        )
        image_polygons.append(image)
        norm = np.array(geometry["openings"][i]["plane_normal"])
        norm /= np.linalg.norm(norm)
        axis = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
        # Equal sampling along the four edges to within ~5 cm, endpoints sampled only once.
        perimeter = np.concatenate(
            [
                a + (b - a) * np.arange(n)[:, None] / n
                for a, b in zip(q, np.roll(q, -1, axis=0), strict=True)
                if (n := int(np.ceil(np.linalg.norm(b - a) / 0.05)))
            ]
        )
        rows.append(
            {
                "within_annotated_region": bool(in_scope),
                "visible_projected_area_px2": float(image.area),
                "projected_xy": uv.tolist(),
                "best_heldout_box_index": best,
                "projection_iou": overlaps[best],
                "iou_all_visible_boxes": overlaps,
                "center_error_px_on_visible_bbox": float(offset)
                if offset is not None
                else None,
                "covers_reference_center": image.covers(
                    Point(ref["boxes"][best]["center_probe"])
                ),
                "perimeter_samples": len(perimeter),
                "distance_to_nearest_laser": nearest_stats(tree, perimeter),
                "normal_plus_0_5m_control": nearest_stats(tree, perimeter + norm * 0.5),
                "normal_minus_0_5m_control": nearest_stats(
                    tree, perimeter - norm * 0.5
                ),
                "one_m_tangential_control": nearest_stats(tree, perimeter + axis),
            }
        )
    ious = np.asarray([r["iou_all_visible_boxes"] for r in rows])
    in_scope = np.asarray([r["within_annotated_region"] for r in rows])
    eligible = (ious >= 0.5) & in_scope[:, None]
    # Maximize the number of qualifying pairs first, then their summed IoU.
    reward = eligible * (min(ious.shape) + 1 + ious)
    ri, ci = linear_sum_assignment(-reward)
    pairs = [[int(i), int(j)] for i, j in zip(ri, ci, strict=True) if eligible[i, j]]
    visible_count = int(in_scope.sum())
    solid_hits = sum(
        any(p.covers(Point(x)) for p in image_polygons) for x in ref["solid_probes"]
    )
    return {
        "scan": scan,
        "entries": rows,
        "exported_quads": len(quads),
        "heldout_source": ref["image"],
        "heldout_reference_boxes": len(gt),
        "heldout_reference_boxes_clipped_by_photo": sum(
            b["clipped"] for b in ref["boxes"]
        ),
        "heldout_matched_boxes_at_iou_0_5": len(pairs),
        "one_to_one_pairs_at_iou_0_5": pairs,
        "projections_outside_annotated_region": len(rows) - visible_count,
        "unmatched_visible_projected_quads": visible_count - len(pairs),
        "unmatched_reference_boxes": len(gt) - len(pairs),
        "solid_control_hits": solid_hits,
        "solid_control_total": len(ref["solid_probes"]),
        "reconstruction_sha256": geometry["mesh_sha256"],
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "heldout_photo_sha256": hashlib.sha256(
            (DATA / "images/dslr_images_undistorted" / ref["image"]).read_bytes()
        ).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=HERE / "heldout-labels.json")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            grade(json.loads(args.geometry.read_bytes()), args.mesh, args.labels),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
