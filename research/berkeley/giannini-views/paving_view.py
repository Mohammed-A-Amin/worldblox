"""Rebuild the approximate source orthoview used when selecting five paving controls."""

import cv2
import numpy as np
import requests
from aerial import turn
from fetch import BASE, ROOT
from PIL import Image
from reconstruct import HERE, load_split, local_xyz, read
from scipy.spatial import cKDTree


def review_images():
    keys = [f"images_2/frame_{i:05}.jpeg" for i in range(1, 459, 16)]
    keys.extend(f"images/frame_{i:05}.jpeg" for i in (1, 138, 184, 230, 276, 322))
    for key in keys:
        file = ROOT / key
        if not file.exists():
            response = requests.get(BASE + key, timeout=45)
            response.raise_for_status()
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(response.content)
        yield file


def main():
    reg = read(HERE / "construction.json")
    rec, _, xyz, good = load_split()
    basis = np.array(reg["world_axes"])
    world = local_xyz(xyz[good], reg) @ basis + reg["world_origin"]
    selected = world[
        (world[:, 0] > 400)
        & (world[:, 0] < 470)
        & (world[:, 2] > 195)
        & (world[:, 2] < 270)
        & (world[:, 1] > 76)
        & (world[:, 1] < 88)
    ]
    z, x = np.mgrid[:800, :800]
    plane = np.column_stack(
        ((405 + (x + 0.5) * 0.075).ravel(), (203 + (z + 0.5) * 0.075).ravel())
    )
    distances, indices = cKDTree(selected[:, [0, 2]]).query(plane, k=12)
    world_points = np.column_stack(
        (plane[:, 0], np.percentile(selected[indices, 1], 25, axis=1), plane[:, 1])
    )
    source_points = (world_points - reg["world_origin"]) @ basis.T / reg[
        "metric_scale"
    ] @ np.array(reg["local_axes"]) + reg["point_origin"]
    result = np.full((len(plane), 3), 235, np.uint8)
    best = np.full(len(plane), -np.inf)
    for file in review_images():
        pose = rec.find_image_with_name(file.name)
        camera = rec.cameras[pose.camera_id]
        extrinsic = pose.cam_from_world().matrix()
        camera_points = source_points @ extrinsic[:, :3].T + extrinsic[:, 3]
        xy = camera.img_from_cam(camera_points)
        center = local_xyz(pose.projection_center(), reg) @ basis + reg["world_origin"]
        delta = world_points - center
        incidence = -delta[:, 1] / np.linalg.norm(delta, axis=1)
        visible = (
            (camera_points[:, 2] > 0)
            & (xy[:, 0] >= 0)
            & (xy[:, 0] < camera.width - 1)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < camera.height - 1)
        )
        keep = (
            visible & (distances[:, 1] < 0.7) & (incidence > 0.13) & (incidence > best)
        )
        photo = np.asarray(Image.open(file))
        pixels = (
            xy[keep] * [photo.shape[1] / camera.width, photo.shape[0] / camera.height]
        ).astype(int)
        result[keep] = photo[pixels[:, 1], pixels[:, 0]]
        best[keep] = incidence[keep]
    intermediate = ROOT / "paving-source.jpg"
    Image.fromarray(result.reshape(800, 800, 3)).save(intermediate)
    cv2.imwrite(
        str(ROOT / "review-paving.jpg"), turn(cv2.imread(str(intermediate)), reg)
    )


if __name__ == "__main__":
    main()
