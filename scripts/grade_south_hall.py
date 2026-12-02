"""Compare an imported building GLB with a reserved photo in an independently fitted camera."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "research/berkeley/south-hall/heldout-2018.json"
FACADES = ROOT / "worldblox/data/facades"


def json_at(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def camera(reference, model_origin):
    controls = json_at(FACADES / "w24024509-controls.json")
    observation = json_at(FACADES / "w24024509-observations.json")
    left, low, right, high = observation["wall_texture"]["metric_bounds"]
    to_wall = cv2.getPerspectiveTransform(
        np.float32(controls["primary_rect_pixels"]),
        np.float32([(left, high), (right, high), (right, low), (left, low)]),
    )
    source, photo = np.asarray(
        reference["controls_2013_2018_px"], dtype=float
    ).transpose(1, 0, 2)
    wall_xy = cv2.perspectiveTransform(source[None], to_wall)[0]
    points = np.column_stack((wall_xy, np.zeros(len(wall_xy))))
    w, h = reference["image_size_px"]
    focal = (
        reference["full_frame_focal_equivalent_mm"] * np.hypot(w, h) / np.hypot(36, 24)
    )
    intrinsics = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    ok, rotation, translation = cv2.solvePnP(
        points, np.ascontiguousarray(photo), intrinsics, None
    )
    if not ok:
        raise ValueError("Held-out wall controls failed camera estimation")
    rotation = cv2.Rodrigues(rotation)[0]
    camera_points = points @ rotation.T + translation.ravel()
    projected = camera_points @ intrinsics.T
    error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - photo, axis=1)
    camera_wall = -rotation.T @ translation.ravel()
    if np.min(camera_points[:, 2]) <= 0 or camera_wall[2] <= 0 or np.median(error) > 5:
        raise ValueError(
            "Invalid camera fit or reprojection on the wrong side of the facade"
        )

    ax, az = reference["axis_east_south"]
    wall_to_world = np.array([[ax, 0, -az], [0, 1, 0], [az, 0, ax]])
    world_origin = np.asarray(reference["facade_origin_east_up_south_m"]) - model_origin
    cv_to_model = np.eye(4)
    cv_to_model[:3, :3] = wall_to_world @ rotation.T
    cv_to_model[:3, 3] = world_origin + wall_to_world @ camera_wall
    return intrinsics, cv_to_model, error


def parts(model):
    scene = trimesh.load(model, force="scene", process=False)
    for node in sorted(scene.graph.nodes_geometry):
        matrix, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(matrix)
        material = getattr(mesh.visual, "material", None)
        yield node, getattr(material, "name", None), mesh


def evaluate(model, reference, intrinsics, pose):
    w, h = reference["image_size_px"]
    mask = np.zeros((h, w), dtype=np.uint8)
    groups = ("facade_window_glass_px", "dormer_glass_px", "solid_wall_or_roof_px")
    probes = [(key, pixel) for key in groups for pixel in reference[key]]
    pixels = np.asarray([p for _, p in probes])
    homogeneous_pixels = np.column_stack((pixels, np.ones(len(pixels))))
    rays = np.linalg.solve(intrinsics, homogeneous_pixels.T).T
    directions = trimesh.unitize(rays @ pose[:3, :3].T)
    origins = np.repeat(pose[None, :3, 3], len(probes), axis=0)
    hits = [{"distance_m": np.inf, "node": None, "material": None} for _ in probes]

    for node, material, mesh in parts(model):
        camera_points = (mesh.vertices - pose[:3, 3]) @ pose[:3, :3]
        if camera_points[:, 2].min() <= 0:
            raise ValueError(f"Building geometry crosses the camera plane: {node}")
        image_points = camera_points @ intrinsics.T
        uv = np.rint(image_points[:, :2] / image_points[:, 2:]).astype(np.int32)
        for triangle in uv[mesh.faces]:
            cv2.fillConvexPoly(mask, triangle, 1)
        locations, indices, _ = mesh.ray.intersects_location(
            origins, directions, multiple_hits=False
        )
        for point, idx in zip(locations, indices):
            depth = float(np.linalg.norm(point - origins[idx]))
            if depth < hits[idx]["distance_m"]:
                hits[idx] = {"distance_m": depth, "node": node, "material": material}

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 5), np.uint8))
    skyline = []
    for x, expected in reference["roofline_px"]:
        rows = np.flatnonzero(mask[:, x])
        measured = int(rows[0]) if len(rows) else None
        skyline.append({"x": x, "photo_y": expected, "mesh_y": measured})
    errors = np.array(
        [abs(p["mesh_y"] - p["photo_y"]) for p in skyline if p["mesh_y"] is not None]
    )
    if not len(errors):
        raise ValueError("No comparable projected roof positions")
    counts = {}
    for (group, pixel), hit in zip(probes, hits):
        label = f"{hit['node']} {hit['material']}".lower()
        # Some GLBs merge frames with panes. Count a ray on an explicit window or glazing
        # component; record the raw nearest hit so combined parts remain apparent.
        opening = any(
            token in label
            for token in (
                "glazing",
                "glass",
                "observed_openings",
                "windowpane",
                "window_sash",
                "blind_slat",
            )
        )
        success = bool(hit["node"]) and (opening == (group != "solid_wall_or_roof_px"))
        hit.update({"group": group, "xy": pixel, "aperture": opening, "match": success})
        if not hit["node"]:
            hit["distance_m"] = None
        counts.setdefault(group, {"matches": 0, "probes": 0})
        counts[group]["probes"] += 1
        counts[group]["matches"] += int(success)
    return {
        "roofline_columns": len(skyline),
        "roofline_hits": len(errors),
        "roofline_median_absolute_px": float(np.median(errors)),
        "roofline_p90_absolute_px": float(np.quantile(errors, 0.9)),
        "roofline_mean_absolute_px": float(errors.mean()),
        "probe_counts": counts,
        "roofline": skyline,
        "probes": hits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--photo",
        type=Path,
        help="Write an attributed annotated image from the pinned original",
    )
    args = parser.parse_args()
    reference = json_at(REFERENCE)
    origin = np.array(json_at(args.manifest)["origin_east_up_south_m"], dtype=float)
    intrinsic, pose, error = camera(reference, origin)
    report = evaluate(args.model, reference, intrinsic, pose)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.update(
        {
            "model_sha256": digest(args.model),
            "reference_sha256": digest(REFERENCE),
            "image_size_px": reference["image_size_px"],
            "intrinsics_px": intrinsic.tolist(),
            "cv_camera_to_gltf_model_m": pose.tolist(),
            "model_origin_east_up_south_m": origin.tolist(),
            "entrance_grade_local_m": reference["facade_origin_east_up_south_m"][1]
            - origin[1],
            "entrance_wall_origin_local_m": (
                np.array(reference["facade_origin_east_up_south_m"]) - origin
            ).tolist(),
            "entrance_wall_axis_east_south": reference["axis_east_south"],
            "control_count": len(error),
            "control_median_reprojection_px": float(np.median(error)),
            "control_p90_reprojection_px": float(np.percentile(error, 90)),
        }
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.photo:
        if digest(args.photo) != reference["original_sha256"]:
            raise ValueError(
                "The supplied photo differs from the frozen full-resolution source"
            )
        image = cv2.resize(
            cv2.imread(str(args.photo)),
            tuple(reference["image_size_px"]),
            interpolation=cv2.INTER_AREA,
        )
        for sample in report["roofline"]:
            x, reference_y, measured_y = (
                sample["x"],
                sample["photo_y"],
                sample["mesh_y"],
            )
            cv2.circle(image, (x, reference_y), 2, (20, 200, 255), -1)
            if measured_y is not None:
                cv2.circle(image, (x, measured_y), 2, (255, 210, 20), -1)
        for sample in report["probes"]:
            color = (50, 215, 65) if sample["match"] else (35, 45, 250)
            cv2.circle(image, sample["xy"], 4, color, 2)
        credit = np.full((55, image.shape[1], 3), 35, dtype=np.uint8)
        cv2.putText(
            credit,
            "Roofline: orange reference / cyan mesh. Probes: green match / red mismatch.",
            (10, 21),
            0,
            0.46,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            credit,
            "South Hall at UC Berkeley, HOUYIMIN (2018), CC BY-SA 4.0. Resized and annotated.",
            (10, 44),
            0,
            0.46,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(
            str(args.output.with_suffix(".jpg")), np.vstack((image, credit))
        ):
            raise OSError("Could not write the annotated comparison")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    "roofline_median_absolute_px",
                    "roofline_p90_absolute_px",
                    "probe_counts",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
