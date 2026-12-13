"""Calibrate two Gilman ground photos to the independently surveyed south door planter gap."""

from pathlib import Path
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
# Survey controls selected in centimetre-scale elevation slices. Relative elevation is NAVD88 minus 106.6.
NORTH = (43.15, 2.39, 0.50, 0.04)
SOUTH = (45.94, 2.47, 0.53, 0.04)
NEAR_WALL = 0.15

PHOTOS = {
    "Entrance-Left": {
        "points": [[562, 426], [563, 467], [484, 417], [485, 451], [289, 462], [293, 522]],
        "vertical_lines": [[[275, 68], [283, 464]], [[439, 102], [449, 452]], [[363, 253], [371, 462]]],
        "station_lines": [[[269, 55], [437, 90]], [[298, 474], [434, 448]]],
        "outer_door_lines": [[[285, 79], [296, 471]], [[430, 108], [437, 454]], [[285, 79], [430, 108]]],
        "door_back_points": [[290, 94], [426, 122], [298, 472], [432, 450], [297, 229], [423, 245], [358, 101], [356, 235]],
        "start_camera": [46.2, 3.3, 1.64],
        "frame": [800, 600],
    },
    "Building": {
        "points": [[286, 475], [286, 517], [209, 461], [209, 497]],
        "vertical_lines": [[[157, 155], [157, 520]], [[113, 301], [114, 530]], [[357, 83], [366, 264]]],
        "station_lines": [[[0, 105], [164, 146]], [[2, 546], [152, 513]], [[291, 253], [368, 266]], [[288, 474], [713, 381]]],
        "outer_door_lines": [None, [[147, 150], [153, 529]], [[0, 121], [147, 150]]],
        "door_back_points": [None, [141, 164], None, [149, 517], None, [143, 286], [70, 154], [71, 274]],
        "start_camera": [46.7, 3.4, 1.67],
        "frame": [800, 600],
    },
}


def image_line(points):
    a, b = np.c_[points, np.ones(2)]
    line = np.cross(a, b)
    return line / np.linalg.norm(line[:2])


def unpack(values):
    return values[:3], Rotation.from_rotvec(values[3:6]).as_matrix(), values[6]


def project(points, values, center, directions=False):
    eye, rotation, focal = unpack(values)
    ray = ((points if directions else points - eye) @ rotation.T)
    return np.c_[focal * ray[:, :2] + center * ray[:, 2:], ray[:, 2]]


def fit(photo, north, south, inner, hold=None):
    stn, depth, top, bottom = north
    sts, depths, tops, bottoms = south
    world = np.array([[stn, depth, top], [stn, depth, bottom], [stn, inner, top], [stn, inner, bottom], [sts, depths, tops], [sts, depths, bottoms]])[:len(photo['points'])]
    pixel = np.asarray(photo['points'])
    center = np.asarray(photo['frame']) / 2
    station = [image_line(ln) for ln in photo['station_lines']]
    vertical = [image_line(ln) for ln in photo['vertical_lines']]
    available = np.arange(len(world)) != hold

    def residual(values):
        projection = project(world[available], values, center)
        anchors = ((projection[:, :2] / projection[:, 2:] - pixel[available]) / 3).ravel()
        horizontal, upright = project(np.array([[1, 0, 0], [0, 0, 1]]), values, center, directions=True)
        straight = [*(np.array(station) @ horizontal), *(np.array(vertical) @ upright)]
        return np.r_[anchors, np.asarray(straight) / 5, (values[6] - 668) / 30]

    eye = np.array(photo['start_camera'])
    look = np.array([44.55, 0, 1.64]) - eye
    look /= np.linalg.norm(look)
    right = np.cross(look, (0, 0, 1))
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    orient = Rotation.from_matrix(np.array([right, down, look])).as_rotvec()
    opt = least_squares(residual, np.r_[eye, orient, 668], max_nfev=150, bounds=([40, 2, .9, -6.4, -6.4, -6.4, 580], [50, 8, 2.5, 6.4, 6.4, 6.4, 770]))
    pixels_h = project(world, opt.x, center)
    control_pixels = pixels_h[:, :2] / pixels_h[:, 2:]
    return opt.x, control_pixels - pixel


def plane_points(points, values, center, offset):
    eye, rotation, focal = unpack(values)
    rays = np.c_[(np.asarray(points) - center) / focal, np.ones(len(points))] @ rotation
    return eye + ((offset - eye[1]) / rays[:, 1])[:, None] * rays


def interpret(photo, values, offset):
    frame_center = np.asarray(photo['frame']) / 2
    frame_lines = [plane_points(line, values, frame_center, offset) if line else None for line in photo['outer_door_lines']]
    sides = [np.mean(line[:, 0]) if line is not None else None for line in frame_lines[:2]]
    heights = [np.mean(frame_lines[-1][:, 2]) + 106.6, *[float(line[-1, 2] + 106.6) for line in frame_lines[:2] if line is not None]]
    return sides + heights


def run():
    values = {}
    for name, photo in PHOTOS.items():
        eye, residual = fit(photo, NORTH, SOUTH, NEAR_WALL)
        record = {'fit_controls_pixel_residuals': residual.tolist(), 'camera_relative': eye.tolist(), 'outer_face_station_then_elevs_m': interpret(photo, eye, 0.0), 'leave_one_control_out_m': [], 'survey_control_jitter_outcomes': []}
        for i in range(len(photo['points'])):
            alternate, errors = fit(photo, NORTH, SOUTH, NEAR_WALL, hold=i)
            record['leave_one_control_out_m'].append({'hold': i, 'error_px': np.linalg.norm(errors[i]), 'result': interpret(photo, alternate, 0.0)})
        rng = np.random.default_rng(60)
        for _ in range(75):
            north = np.asarray(NORTH) + rng.normal(0, [0.12, 0.09, 0.035, 0.035])
            south = np.asarray(SOUTH) + rng.normal(0, [0.15, 0.09, 0.035, 0.035])
            alternate, errors = fit(photo, north, south, rng.normal(NEAR_WALL, 0.10))
            record['survey_control_jitter_outcomes'].append(interpret(photo, alternate, rng.normal(0.0, 0.10)))
        cols = zip(*record.pop('survey_control_jitter_outcomes'))
        record['survey_control_jitter_quantiles_m'] = [
            np.quantile(column, [0.05, 0.50, 0.95]).tolist() if column[0] is not None else None
            for column in cols
        ]
        record['fit_rmse'] = np.sqrt((residual ** 2).sum(axis=1).mean())
        record['occluded_inner_corner_sensitivity'] = []
        for depth in (0.35, 0.65, 0.95, 1.10, 1.25):
            alternate, errors = fit(photo, NORTH, SOUTH, depth)
            record['occluded_inner_corner_sensitivity'].append({
                'inner_depth_m': depth,
                'fit_rmse_px': np.sqrt((errors ** 2).sum(axis=1).mean()),
                'opening': interpret(photo, alternate, 0.0),
            })
        values[name] = record
    (HERE/'south-door-calibration.json').write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')
    for name, record in values.items():
        print(name, 'pixel rmse', record['fit_rmse'], 'outer', record['outer_face_station_then_elevs_m'], 'range', record['survey_control_jitter_quantiles_m'])


if __name__ == '__main__':
    run()
