"""Test whether recovered photo tracks can be assigned to the mapped facade in meters."""

import json
from pathlib import Path

import numpy as np
import pycolmap as pc
import shapely
from PIL import Image, ImageDraw
from recover import OUT, locate

from worldblox.grid import Grid
from worldblox.mapdata import load_map


def evaluate(fid, split, grid, footprint):
    folder = OUT / fid
    model = pc.Reconstruction(folder / "forward/0")
    frames = {f["id"] + ".png": f for g in split["groups"] for f in g["frames"]}
    images = [model.image(idx) for idx in model.reg_image_ids()]
    centers = np.array([i.projection_center() for i in images])
    # The uncalibrated mount is assumed upright. GPS supplies horizontal scale and yaw.
    down = np.mean([i.cam_from_world().rotation.matrix()[1] for i in images], axis=0)
    down /= np.linalg.norm(down)
    right = images[0].cam_from_world().rotation.matrix()[0]
    right -= down * (right @ down)
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(right, down)])
    local = centers @ basis

    def gps(name):
        f = frames[name]
        return grid.project(float(f["lng"]), float(f["lat"]))

    world = np.array([gps(i.name) for i in images])
    a = local - local.mean(axis=0)
    b = world - world.mean(axis=0)
    u, sv, vt = np.linalg.svd(a.T @ b)
    sign = np.array([1, -np.linalg.det(u @ vt)])
    rotation = (u * sign) @ vt
    scale = (sv @ sign) / np.sum(a * a)

    def place(x):
        return (x @ basis - local.mean(axis=0)) @ rotation * scale + world.mean(axis=0)

    held_names = [
        f["id"] + ".png"
        for g in split["groups"]
        if g["role"] == "reserved_2019"
        for f in g["frames"]
    ]
    with pc.Database.open(folder / "matching.db") as db:
        held = locate(model, db, held_names)
    distances = [
        float(np.linalg.norm(place(np.array(r["local_center"])) - gps(r["photo"])))
        for r in held
        if "local_center" in r
    ]
    points = place(np.array([p.xyz for p in model.points3D.values()]))
    wall = footprint.boundary
    near = lambda p: shapely.distance(shapely.points(p), wall) <= 2
    counts = {
        str(offset): int(near(points + offset).sum())
        for offset in [
            np.array([0, 0]),
            np.array([5, 0]),
            np.array([-5, 0]),
            np.array([0, 5]),
            np.array([0, -5]),
        ]
    }
    sample = sorted(images, key=lambda im: im.name)[len(images) // 2]
    preview = Image.open(folder / "images" / sample.name).convert("RGB")
    draw = ImageDraw.Draw(preview)
    candidates = 0
    for observation in sample.points2D:
        if not observation.has_point3D():
            continue
        point = place(model.point3D(observation.point3D_id).xyz)
        if near(point[None, :])[0]:
            x, y = observation.xy
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="yellow", width=2)
            candidates += 1
    preview.save(folder / "footprint-candidates.jpg", quality=92)
    return {
        "building": fid,
        "preview_photo": sample.name,
        "preview_candidates": candidates,
        "construction_cameras": len(images),
        "points": len(points),
        "scale_m_per_unit": scale,
        "fit_gps_residuals_m": np.linalg.norm(place(centers) - world, axis=1).tolist(),
        "reserved_gps_discrepancies_m": distances,
        "points_within_2m_of_footprint_boundary_by_translation_east_south_m": counts,
        "reserved": held,
    }


if __name__ == "__main__":
    grid = Grid()
    polys = {k: p for k, p, _ in load_map(grid, Path(".cache/osm"))[0]}
    sites = json.loads(
        Path("research/berkeley/kartaview-facades/split.json").read_text()
    )["sites"]
    print(
        json.dumps([evaluate(k, s, grid, polys[k]) for k, s in sites.items()], indent=2)
    )
