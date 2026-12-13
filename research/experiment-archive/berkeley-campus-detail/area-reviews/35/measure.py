"""Project manually marked portal features and compare with the packed campus."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon
from PIL import Image, ImageDraw
import trimesh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DETAIL = OUT.parents[1]
NATIVE = DETAIL / "refined"
sys.path.insert(0, str(OUT.parent / "05"))
from native_subset import read_native  # noqa: E402
from native_subset import triangles as decode_triangles  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def project(matrix, points):
    homogeneous = np.c_[points, np.ones(len(points))] @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def homography(station_up, pixels):
    # Normalize both coordinate systems before solving the homogeneous equations.
    transforms = []
    for pairs in (station_up, pixels):
        scale = np.sqrt(2) / np.linalg.norm(pairs - pairs.mean(0), axis=1).mean()
        matrix = np.diag([scale, scale, 1.0])
        matrix[:2, 2] = -scale * pairs.mean(0)
        transforms.append(matrix)
    source, dest = transforms
    rows = []
    for (s, h), (x, y) in zip(project(source, station_up), project(dest, pixels)):
        rows.extend([[s, h, 1, 0, 0, 0, -x*s, -x*h, -x],
                     [0, 0, 0, s, h, 1, -y*s, -y*h, -y]])
    _, _, v = np.linalg.svd(rows)
    return np.linalg.inv(dest) @ v[-1].reshape(3, 3) @ source


def packed_wall(package, native, origin, key, start, axis, outward, length):
    entry = next(m for m in native["meshes"] if m["key"] == key)
    tri = decode_triangles(package, entry, native["metersPerStud"], origin)
    horizontal = tri[:, :, [0, 2]] - start
    station, offsets = horizontal @ axis, horizontal @ outward
    near = (np.max(np.abs(offsets), axis=1) < 0.20) & (
        (station.min(1) >= -0.1) & (station.max(1) <= length + 0.1)
    )
    wall = tri[near]
    assert len(wall) and np.isfinite(wall).all()
    return {
        "node": entry["node"], "mesh": key, "near_edge_triangles": len(wall),
        "normal_offset_bounds_m": [float(offsets[near].min()), float(offsets[near].max())],
        "elevation_bounds_m": [float(wall[:, :, 1].min()), float(wall[:, :, 1].max())],
        "station_bounds_m": [float(station[near].min()), float(station[near].max())],
    }


def overlay(filename, output, observations, predictions):
    photo = Image.open(OUT / filename).convert("RGB")
    draw = ImageDraw.Draw(photo)
    for points, color in observations:
        for x, y in points:
            draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
    for x, y in predictions:
        draw.line([(x-5, y), (x+5, y)], fill="magenta", width=2)
        draw.line([(x, y-5), (x, y+5)], fill="magenta", width=2)
    photo.save(OUT / output, quality=92)


def main():
    marks = read(OUT / "landmarks.json")
    geometry = read(NATIVE / "Rebuilt/geometry/manifest.json")
    origin = np.array(geometry["assembled_origin_east_up_south_m"])
    package, native = read_native(next(NATIVE.glob("Roblox Studio/**/*.rbxlx")))
    edges = read(ROOT / "build/wall-observability/edges.json")["features"]
    wall = {}
    for edge_id, mesh in (("w24025042-e0006", "mesh_01822"),
                          ("w24025042-e0007", "mesh_01822"),
                          ("w24025038-e0004", "mesh_01897")):
        edge = edges[edge_id]
        start, axis, outward = (np.array(edge[key]) for key in ("start", "axis", "outward"))
        wall[edge_id] = {
            **edge,
            "packed": packed_wall(package, native, origin, mesh, start, axis, outward, edge["length_m"]),
        }

    edge = wall["w24025042-e0006"]
    start, axis, outward = (np.array(edge[key]) for key in ("start", "axis", "outward"))
    portal = ROOT / "research/berkeley"
    registration = read(portal / "giannini-views/construction.json")
    toe = read(portal / "giannini-views/toe-fit.json")
    baseline = read(portal / "giannini-portal/construction.json")

    def place(points):
        coordinates = np.asarray(points) @ registration["world_axes"] + registration["world_origin"]
        return (toe["world_refit_scale"] * coordinates @ toe["world_refit_rotation"]
                + toe["world_refit_translation"])

    def station_up(points):
        return np.c_[(points[:, [0, 2]] - start) @ axis, points[:, 1]]

    openings = baseline["openings"]
    mouths = {name: place(opening["mouth"]) for name, opening in openings.items()}
    pixels = marks["giannini"]["front_masonry_mouth"]
    fit_bays = ("left_window", "right_window")
    sx = np.concatenate([station_up(mouths[bay]) for bay in fit_bays])
    px = np.concatenate([pixels[bay] for bay in fit_bays])
    camera = homography(sx, px)
    fit_errors = np.linalg.norm(project(camera, sx) - px, axis=1)
    expected = project(camera, station_up(mouths["door"]))
    observed = np.array(pixels["door"])
    holdout_px = np.linalg.norm(expected - observed, axis=1)
    inverse = np.linalg.inv(camera)
    holdout_metric = np.linalg.norm(
        project(inverse, observed) - station_up(mouths["door"]), axis=1)
    shrink = {}
    for bay in fit_bays:
        keep = np.arange(len(px)) // 4 != fit_bays.index(bay)
        alternate = homography(sx[keep], px[keep])
        shrink[bay] = np.linalg.norm(
            project(alternate, sx[~keep]) - px[~keep], axis=1).tolist()

    # The prior uses one front plane. Recover depth on that plane from station/elevation.
    all_world = np.concatenate(list(mouths.values()))
    all_planar = station_up(all_world)
    departures = (all_world[:, [0, 2]] - start) @ outward
    depth_coeff = np.linalg.lstsq(np.c_[all_planar, np.ones(len(all_planar))], departures, rcond=None)[0]
    assert np.max(np.abs(np.c_[all_planar, np.ones(len(all_planar))] @ depth_coeff - departures)) < 1e-8
    trim = {key: project(inverse, value).tolist()
            for key, value in marks["giannini"]["visible_trim"].items()}
    data = {
        "packed_sha256": hashlib.sha256(package).hexdigest(), "assembled_origin_m": origin.tolist(),
        "walls": wall, "fit_bays": list(fit_bays), "fit_residual_px": fit_errors.tolist(),
        "fit_control_station_elevation_m": sx.tolist(),
        "fit_control_source_pixels": px.tolist(), "station_elevation_to_pixel": camera.tolist(),
        "door_holdout_projection_px": expected.tolist(), "door_holdout_residual_px": holdout_px.tolist(),
        "door_holdout_residual_m_on_control_plane": holdout_metric.tolist(),
        "door_holdout_note": "Top corners visible. Lower corners by the stair and railing are approximate.",
        "leave_one_window_bay_out_px": shrink,
        "portal_openings_station_elevation_m_from_prior": {
            name: station_up(world).tolist() for name, world in mouths.items()},
        "portal_mouth_outward_offset_bounds_m_from_prior": [float(departures.min()), float(departures.max())],
        "portal_openings_world_east_up_south_m_from_prior": {
            name: world.tolist() for name, world in mouths.items()},
        "portal_recess_m_from_prior": {
            name: opening["recess_m"] * toe["world_refit_scale"] for name, opening in openings.items()},
        "trim_station_elevation_m_plane_projections": trim,
        "portal_plane_depth_coefficients_for_station_elevation_constant": depth_coeff.tolist(),
    }
    project_marks = marks["giannini_project_2021"]
    project_px = np.concatenate([project_marks["front_masonry_mouth"][bay] for bay in fit_bays])
    project_camera = homography(sx, project_px)
    project_door = np.array(project_marks["front_masonry_mouth"]["door"])
    project_prediction = project(project_camera, station_up(mouths["door"]))
    project_trim_m = project(np.linalg.inv(project_camera), project_marks["central_stringcourse"])
    door_prediction_poly = Polygon(project_prediction)
    door_observed_poly = Polygon(project_door)
    data["post_retrofit_cross_check"] = {
        "fit_control_source_pixels": project_px.tolist(),
        "station_elevation_to_pixel": project_camera.tolist(),
        "fit_residual_px": np.linalg.norm(project(project_camera, sx) - project_px, axis=1).tolist(),
        "held_door_predicted_px": project_prediction.tolist(),
        "held_door_residual_px": np.linalg.norm(project_prediction - project_door, axis=1).tolist(),
        "held_door_residual_m_on_control_plane": np.linalg.norm(
            project(np.linalg.inv(project_camera), project_door) - station_up(mouths["door"]),
            axis=1).tolist(),
        "held_door_polygon_iou": door_prediction_poly.intersection(door_observed_poly).area
            / door_prediction_poly.union(door_observed_poly).area,
        "stringcourse_station_elevation_m": project_trim_m.tolist(),
        "stringcourse_corner_delta_m_vs_2009": np.linalg.norm(
            project_trim_m - trim["central_stringcourse"], axis=1).tolist(),
    }
    save("measurements.json", data)
    overlay("giannini-capital-strategies.jpg", "giannini-project-marked.jpg",
            [(project_px, "cyan"), (project_door, "orange"),
             (project_marks["central_stringcourse"], "yellow")], project_prediction)
    print("2021 project photo checks", data["post_retrofit_cross_check"])
    reference = "Giannini Hall (Berkeley, CA).JPG"
    overlay(reference, "giannini-marked.jpg", [(px, "cyan"), (observed, "orange"),
                        (np.concatenate(list(marks["giannini"]["visible_trim"].values())), "yellow")], expected)
    print("Fit px", fit_errors, "holdout px", holdout_px, "holdout m", holdout_metric)
    print("Mouth depths", data["portal_mouth_outward_offset_bounds_m_from_prior"])
    for edge_id, evidence in wall.items():
        print(edge_id, evidence["packed"])


if __name__ == "__main__":
    main()
