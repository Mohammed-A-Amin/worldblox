"""Register scored two-view opening masks into an assisted local facade plane."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pyproj import Geod
from shapely.geometry import Polygon


def _apply(h, points):
    return cv2.perspectiveTransform(np.array([points], dtype=np.float64), h)[0]


def triangulate_portico(controls, wall_xy, quad, peer_quad, intrinsics):
    """Recover station, height and outward depth in the registered facade frame."""
    plane = np.column_stack((wall_xy, np.zeros(len(wall_xy))))
    cameras, camera_centers, corner_errors = [], [], []
    for corners in (quad, peer_quad):
        ok, rotation, translation = cv2.solvePnP(plane, corners, intrinsics, None)
        if not ok:
            raise ValueError("Could not estimate facade camera pose")
        rotation = cv2.Rodrigues(rotation)[0]
        camera_centers.append((-rotation.T @ translation).ravel())
        projection = intrinsics @ np.column_stack((rotation, translation))
        cameras.append(projection)
        projected = np.column_stack((plane, np.ones(len(plane)))) @ projection.T
        corner_errors.extend(
            np.linalg.norm(projected[:, :2] / projected[:, 2:] - corners, axis=1)
        )
    if max(corner_errors) > 6 or min(center[2] for center in camera_centers) <= 0:
        raise ValueError("Wall control projection or camera side is inconsistent")

    def recover(pairs):
        first, second = np.asarray(list(pairs.values()), dtype=float).transpose(1, 0, 2)
        raw = cv2.triangulatePoints(*cameras, first.T.copy(), second.T.copy())
        if np.any(np.abs(raw[3]) < 1e-10):
            raise ValueError("Point at infinity in portico observations")
        points = (raw[:3] / raw[3]).T
        errors = []
        for camera, observed in zip(cameras, (first, second)):
            projected = np.column_stack((points, np.ones(len(points)))) @ camera.T
            if np.any(projected[:, 2] <= 0):
                raise ValueError("Architectural control behind camera")
            errors.extend(
                np.linalg.norm(projected[:, :2] / projected[:, 2:] - observed, axis=1)
            )
        directions = [points - center for center in camera_centers]
        directions = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in directions]
        angles = np.degrees(
            np.arccos(np.clip((directions[0] * directions[1]).sum(axis=1), -1, 1))
        )
        if min(angles) < 5 or max(errors) > 5 or not np.all(np.isfinite(points)):
            raise ValueError("Portico observations lack sufficient two-view agreement")
        return dict(zip(pairs, points.round(3).tolist())), round(float(max(errors)), 3)

    points, error = recover(controls["points_px"])
    checks, check_error = recover(controls["check_px"])
    return {
        "points_m": points,
        "check_points_m": checks,
        "reprojection_max_px": error,
        "check_reprojection_max_px": check_error,
        "camera_control_max_px": round(float(max(corner_errors)), 3),
        "basis": "Two same-session CC0 views, assisted pixel correspondences and approximate metric wall control. Check points excluded from geometry fit.",
    }


def _iou(a, b):
    return a.intersection(b).area / max(a.union(b).area, 1e-9)


def read_image(info, name, cache):
    path = cache / (name + ".jpg")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            info["url"], headers={"User-Agent": "Worldblox-class-project/1.0"}
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != info["sha256"]:
            raise ValueError("Source content differs from the pinned photograph")
        path.write_bytes(blob)
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Unexpected hash for {path}")
    im = Image.open(path).convert("RGB")
    im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    return np.asarray(im)


def _preview(images, pairs, path):
    panels = [Image.fromarray(image) for image in images]
    for panel, records in zip(panels, zip(*pairs)):
        draw = ImageDraw.Draw(panel)
        for coords in records:
            points = [tuple(point) for point in coords]
            draw.line([*points, points[0]], fill=(45, 255, 193), width=3)
    sheet = Image.new(
        "RGB", (sum(i.width for i in panels), max(i.height for i in panels))
    )
    offset = 0
    for panel in panels:
        sheet.paste(panel, (offset, 0))
        offset += panel.width
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def register(controls, segments, cache, preview=None, texture=None):
    p, q = controls["primary"], controls["peer"]
    rgb = [read_image(controls["images"][label], label, cache) for label in (p, q)]
    for label, image in zip((p, q), rgb):
        if tuple(segments["images"][label]["size"]) != image.shape[1::-1]:
            raise ValueError("Detection and registration image dimensions disagree")
    det = cv2.SIFT_create()
    (kp0, d0), (kp1, d1) = [
        det.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), None) for i in rgb
    ]
    pairs = cv2.BFMatcher().knnMatch(d0, d1, k=2)
    good = [m for m, n in pairs if m.distance < 0.70 * n.distance]
    primary = np.array([kp0[m.queryIdx].pt for m in good])
    peer = np.array([kp1[m.trainIdx].pt for m in good])
    H, ok = cv2.findHomography(primary, peer, cv2.RANSAC, 3.0)
    if H is None or int(ok.sum()) < 20:
        raise ValueError("Insufficient common building-plane features")
    inlier = ok[:, 0] != 0
    errors = np.linalg.norm(_apply(H, primary[inlier]) - peer[inlier], axis=1)
    if (
        np.quantile(errors, 0.9) > 3.0
        or np.ptp(primary[inlier, 0]) < rgb[0].shape[1] * 0.35
    ):
        raise ValueError(
            "The two images do not establish a broad, stable common wall plane"
        )

    quad = np.array(controls["primary_rect_pixels"], dtype=np.float32)
    rect = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), quad
    )
    h, w = rgb[0].shape[:2]
    focal = controls["focal_length_35mm_equivalent"] * w / 36
    k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    axes = np.linalg.inv(k) @ rect
    unit = axes / np.linalg.norm(axes, axis=0)
    orthogonality = abs(float(unit[:, 0] @ unit[:, 1]))
    if orthogonality > 0.15:
        raise ValueError(
            "Image controls cannot represent an approximately rectangular wall"
        )
    origin = controls["axis_origin_lonlat"]
    geod = Geod(ellps="WGS84")
    heading = geod.inv(*origin, *controls["axis_positive_lonlat"])[0]
    stations = []
    for point in controls["wing_break_controls_lonlat"]:
        az, _, distance = geod.inv(*origin, *point)
        stations.append(float(distance * np.cos(np.deg2rad(az - heading))))
    width = stations[1] - stations[0]
    height = width * np.linalg.norm(axes[:, 1]) / np.linalg.norm(axes[:, 0])
    inverse = np.linalg.inv(rect)
    base = _apply(inverse, [controls["visible_wall_base_pixels"]])[0]
    door = _apply(inverse, [controls["held_door_center_pixels"]])[0]
    door_error = abs(width * door[0] + stations[0])
    if door_error > 1.5:
        raise ValueError("Independent mapped entrance missed by more than 1.5 meters")

    def metric(points):
        uv = _apply(inverse, points)
        return np.column_stack(
            (stations[0] + width * uv[:, 0], height * (base[1] - uv[:, 1]))
        )

    secondary = [
        (d, Polygon(d["mask"]).buffer(0)) for d in segments["images"][q]["features"]
    ]
    accepted = []
    pairs = []
    outlines = []
    for primary_det in sorted(
        segments["images"][p]["features"], key=lambda d: -d["score"]
    ):
        mask = np.array(primary_det["mask"])
        shape = Polygon(mask).buffer(0)
        if not isinstance(shape, Polygon) or shape.area < 50:
            continue
        # Exclude dormers, side wings and the wings' projecting chimneys from this wall's plane.
        center_uv = _apply(inverse, [np.asarray(shape.centroid.coords)[0]])[0]
        if not (0.00 < center_uv[0] < 1.0 and 0.05 < center_uv[1] < base[1] + 0.02):
            continue
        transported = Polygon(_apply(H, mask)).buffer(0)
        matches = [
            (_iou(transported, s), d)
            for d, s in secondary
            if d["label"] == primary_det["label"]
        ]
        if not matches:
            continue
        overlap, other = max(matches, key=lambda pair: pair[0])
        if overlap < 0.42 or any(_iou(shape.envelope, s.envelope) > 0.40 for s in outlines):
            continue
        profile = Polygon(metric(mask)).buffer(0).simplify(0.08, preserve_topology=True)
        if not isinstance(profile, Polygon) or not 0.12 < profile.area < 19:
            continue
        color_mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(color_mask, [mask.astype(np.int32)], 1)
        rgb_med = np.median(rgb[0][color_mask > 0], axis=0).astype(int).tolist()
        accepted.append(
            {
                "label": primary_det["label"],
                "observed_rgb": rgb_med,
                "profile_m": np.round(profile.exterior.coords, 3)[:-1].tolist(),
                "peer_mask_iou": round(overlap, 3),
                "detector_scores": [primary_det["score"], other["score"]],
            }
        )
        outlines.append(shape)
        pairs.append((primary_det["mask"], other["mask"]))
    if not accepted:
        raise ValueError("No semantic openings survived both views")
    if preview is not None:
        _preview(rgb, pairs, preview)
    wall = np.zeros((h, w), np.uint8)
    cv2.fillPoly(wall, [quad.astype(np.int32)], 1)
    arr = rgb[0].astype(int)
    r, g, b = arr.transpose(2, 0, 1)
    brick = (wall > 0) & (r > g * 1.10) & (r > b * 1.04) & (r > 35) & (r < 190)
    if int(brick.sum()) < 500:
        raise ValueError("Insufficient visible masonry pixels for color estimate")
    support = np.asarray(controls["unobstructed_masonry_pixels"], dtype=np.float32)
    bounds = [stations[0], height*(base[1]-1), stations[1], height*base[1]]
    if texture is not None:
        # Mask the native pixels before interpolation to exclude foliage and projecting structures.
        source = np.array(Image.open(cache/(p+".jpg")).convert("RGB"))
        scale = np.diag([source.shape[1]/w, source.shape[0]/h, 1.0])
        support_full = _apply(scale, support).round().astype(np.int32)
        coverage = np.zeros(source.shape[:2], np.uint8)
        cv2.fillPoly(coverage, [support_full], 1)
        fill = np.median(arr[brick], axis=0).astype(np.uint8)
        source[coverage==0] = fill
        size = (1024, 512)
        warp = np.diag([size[0]-1,size[1]-1,1.]) @ inverse @ np.linalg.inv(scale)
        image = cv2.warpPerspective(source, warp, size, borderValue=fill.tolist())
        texture.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(texture, quality=92, subsampling=0)
    observation = {
        "wall_texture": {"file":controls["feature_id"]+"-wall.jpg",
                         "metric_bounds":np.round(bounds,5).tolist(),
                         "support_profile_m":np.round(metric(support),4).tolist(),
                         "support_description":controls["texture_support"]},
        "feature_id": controls["feature_id"],
        "axis_origin_lonlat": origin,
        "axis_positive_lonlat": controls["axis_positive_lonlat"],
        "datum_station_m": round(stations[0] + width * base[0], 3),
        "observed_wall_stations_m": np.round(stations, 3).tolist(),
        "observed_brick_rgb": np.median(arr[brick], axis=0).astype(int).tolist(),
        "registration": {
            "method": "agent-annotated planar controls, EXIF focal length, SIFT+RANSAC, Grounding DINO+SAM2",
            "photo_group": controls["photo_group"],
            "independent_photo_groups": 1,
            "image_width_px": w,
            "sift_inliers": int(ok.sum()),
            "sift_matches": len(good),
            "inlier_median_px": round(float(np.median(errors)), 3),
            "inlier_p90_px": round(float(np.quantile(errors, 0.9)), 3),
            "plane_axis_dot": round(orthogonality, 4),
            "held_mapped_door_horizontal_error_m": round(float(door_error), 3),
            "calibration": controls["alignment"],
            "detector": segments["detector"],
            "detector_revision": segments["detector_revision"],
            "segmenter": segments["segmenter"],
            "segmenter_revision": segments["segmenter_revision"],
        },
        "sources": [controls["map_controls"]]
        + [controls["images"][k]["source"] for k in (p, q)],
        "openings": accepted,
    }
    if "portico" in controls:
        observation["portico"] = triangulate_portico(
            controls["portico"], metric(quad), quad.astype(float), _apply(H, quad), k
        )
    return observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("segments", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--preview", type=Path, help="Save two source views with their confirmed masks"
    )
    parser.add_argument("--texture", type=Path, help="Save the rectified supported wall texture as JPEG")
    args = parser.parse_args()
    obs = register(
        json.loads(args.controls.read_text()),
        json.loads(args.segments.read_text()),
        args.cache,
        args.preview,
        args.texture,
    )
    args.output.write_text(json.dumps(obs, indent=2) + "\n")
    print(obs["feature_id"], len(obs["openings"]), obs["registration"])
