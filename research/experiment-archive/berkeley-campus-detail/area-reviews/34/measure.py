"""Fit a photo plane against the packed Durant west wall and export its checks."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
BUILD = OUT.parents[2]
EDGES = json.loads((BUILD / 'wall-observability/edges.json').read_text())['features']
EDGE = EDGES['w24025026-e0001']

# Marks were picked on the 1000 x 750 review image; scale to original pixels.
MARKS = {
    'west_cornice_north': (188, 297), 'shared_cornice_corner': (525, 38),
    'south_cornice_east': (887, 256),
    'west_belt_north': (198, 490), 'shared_belt_corner': (535, 450),
    'south_belt_east': (887, 469),
    'west_door': [(280, 518), (304, 517), (301, 586), (277, 588)],
    'west_basement_north_window': [(236, 519), (252, 519), (251, 544), (235, 545)],
    'west_middle_north_plain_window': [(216, 429), (230, 425), (228, 485), (214, 486)],
    'west_middle_pediment_north_window': [(250, 412), (272, 405), (269, 481), (247, 483)],
    'west_middle_pediment_center_window': [(298, 397), (324, 388), (322, 474), (296, 477)],
    'west_middle_pediment_south_window': [(359, 381), (391, 371), (390, 466), (357, 470)],
    'west_middle_south_plain_window': [(442, 355), (478, 344), (480, 453), (440, 458)],
    'west_upper_north_plain_window': [(217, 333), (233, 324), (231, 379), (216, 387)],
    'west_upper_north_paired_window': [(249, 318), (281, 298), (278, 365), (247, 378)],
    'west_upper_center_paired_window': [(296, 288), (332, 266), (330, 345), (294, 359)],
    'west_upper_south_paired_window': [(349, 252), (402, 224), (401, 315), (348, 334)],
    'west_upper_south_plain_window': [(440, 203), (478, 179), (479, 271), (440, 289)],
    'west_pediment_north': [(243, 397), (259, 381), (277, 387)],
    'west_pediment_center': [(286, 381), (311, 362), (332, 370)],
    'west_pediment_south': [(344, 361), (371, 336), (401, 346)],
}
P = {k: 4 * np.asarray(v, dtype=float) for k, v in MARKS.items()}


def line(a, b):
    return np.cross([*P[a], 1], [*P[b], 1])


def intersection(first, second):
    homogeneous = np.cross(first, second)
    return homogeneous[:2] / homogeneous[2]


def solve():
    west = intersection(line('west_cornice_north', 'shared_cornice_corner'),
                        line('west_belt_north', 'shared_belt_corner'))
    south = intersection(line('shared_cornice_corner', 'south_cornice_east'),
                         line('shared_belt_corner', 'south_belt_east'))
    center = np.array([2000, 1500])
    focal_squared = -float((west - center) @ (south - center))
    assert focal_squared > 0
    focal = np.sqrt(focal_squared)

    def ray(pixel):
        return np.r_[(pixel - center) / focal, 1.]

    across = ray(west)
    across /= np.linalg.norm(across)
    along_south_wall = ray(south)
    along_south_wall /= np.linalg.norm(along_south_wall)
    up = np.cross(across, along_south_wall)
    if up[1] > 0:
        up = -up
    normal = np.cross(across, up)
    corner = ray(P['shared_cornice_corner'])
    north = ray(P['west_cornice_north'])
    separation = north * (corner @ normal) / (north @ normal) - corner
    corner *= EDGE['length_m'] / (separation @ across)
    assert corner[2] > 0

    def measure(pixel):
        direction = ray(pixel)
        local = direction * (corner @ normal) / (direction @ normal) - corner
        return [float(local @ across), float(local @ up + 96.92756050960503)]

    measured = {key: [measure(point) for point in pixels] if pixels.ndim == 2
                else measure(pixels) for key, pixels in P.items()
                if key not in ('south_cornice_east', 'south_belt_east')}
    return measured, dict(focal_px=float(focal), west_vp_px=west.tolist(),
                          return_vp_px=south.tolist())


if __name__ == '__main__':
    values, camera = solve()
    for name, points in values.items():
        print(name, np.round(points, 3).tolist())
    print(camera)


def compare_second_view():
    """Use three bays at two levels and withhold the west door."""
    second = {
        'west_upper_north_plain_window': [(186, 120), (239, 113)],
        'west_upper_south_paired_window': [(670, 59), (814, 43)],
        'west_middle_north_plain_window': [(183, 296), (230, 290)],
        'west_middle_pediment_south_window': [(710, 264), (781, 254)],
    }
    a, b = [], []
    for key, targets in second.items():
        for (u, v), (x, y) in zip(P[key][:2] / 4000, np.asarray(targets) * .001):
            a.extend([[u, v, 1, 0, 0, 0, -x*u, -x*v],
                      [0, 0, 0, u, v, 1, -y*u, -y*v]])
            b.extend([x, y])
    matrix = np.r_[np.linalg.lstsq(a, b, rcond=None)[0], 1].reshape(3, 3)

    def reproject(points):
        homogeneous = np.c_[points / 4000, np.ones(len(points))] @ matrix.T
        return 800 * homogeneous[:, :2] / homogeneous[:, 2:]

    measured = .8 * np.array([(512, 451), (583, 448), (587, 572), (512, 574)])
    predicted = reproject(P['west_door'])
    control_residuals = [
        np.linalg.norm(reproject(P[key][:2]) - .8 * np.asarray(targets), axis=1)
        for key, targets in second.items()
    ]
    return dict(
        control_landmarks_odac_px={k: (.8 * np.asarray(v)).tolist() for k, v in second.items()},
        control_rms_px=float(np.sqrt(np.mean(np.square(control_residuals)))),
        observed_door_odac_px=measured.tolist(), projected_door_odac_px=predicted.tolist(),
        door_corner_error_odac_px=np.linalg.norm(predicted - measured, axis=1).tolist(),
    )
