"""Test survey-supported endpoint extension across the mapped part boundary."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point
from scipy.spatial import cKDTree

from li_ka_members import run
from part_roof_heights import FLIGHTS, Grid, extract, load_map


def extend(parts, cloud):
    tree = cKDTree(cloud[:, :2])
    for part in parts:
        axis = np.array(part['axis'])
        normal = np.array([-axis[1], axis[0]])
        center = np.array(part['center'])
        half = part['length_m'] / 2
        gains = []
        for sign in [-1, 1]:
            end = center + sign * axis * half
            near = cloud[tree.query_ball_point(end, 3.2)]
            band = near[abs(near[:, 2] - part['top_m']) < .30]
            delta = band[:, :2] - end
            along = sign * (delta @ axis)
            across = abs(delta @ normal)
            gain = 0.
            for start in np.arange(0, 2.8, .25):
                station = (along >= start) & (along < start + .45)
                core = station & (across < .13)
                flank = station & (across > .20) & (across < .46)
                if core.sum() < 2 or flank.sum() > core.sum():
                    break
                gain = max(gain, float(along[core].max()))
            gains.append(gain)
        part['center'] = (center + axis * (gains[1] - gains[0]) / 2).tolist()
        part['length_m'] += sum(gains)
        part['extensions_m'] = gains
    return parts


def trial(base, out, *, echo_mode="last"):
    grid = Grid()
    features, _, _ = load_map(grid, Path('.cache/osm'))
    polygon = next(poly for fid, poly, _ in features if fid == 'w669491486')
    points = extract(grid, polygon.buffer(4), FLIGHTS[0], point_source_ids=True)
    result = run(base, out, lambda parts: extend(parts, points), echo_mode=echo_mode)
    tips = []
    for part in result['members']:
        for sign, gain in zip([-1, 1], part['extensions_m']):
            xy = np.array(part['center']) + sign * np.array(part['axis']) * part['length_m'] / 2
            if gain > 0:
                tips.append(polygon.distance(Point(xy)))
    result['extended_tips'] = len(tips)
    result['extended_tips_outside_part'] = sum(distance > .01 for distance in tips)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--echo-mode', choices=['last','all','adaptive'], default='last')
    args = parser.parse_args()
    print(json.dumps(trial(args.base, args.out, echo_mode=args.echo_mode), indent=2))
