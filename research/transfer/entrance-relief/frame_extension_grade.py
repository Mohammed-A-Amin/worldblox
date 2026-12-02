"""Grade only the footprint and height newly covered by endpoint extensions."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import LineString
from part_roof_heights import FLIGHTS, Grid, extract, load_map


def footprint(member):
    delta = np.asarray(member['axis']) * member['length_m'] / 2
    center = np.asarray(member['center'])
    return LineString([center - delta, center + delta]).buffer(member['width_m'] / 2, cap_style='flat')


def grade(original, candidate):
    grid = Grid()
    features, _, _ = load_map(grid, Path('.cache/osm'))
    poly = next(poly for fid, poly, _ in features if fid == 'w669491486')
    old = json.loads(original.read_text())['members']
    new = json.loads(candidate.read_text())['members']
    patches = []
    for a, b in zip(old, new, strict=True):
        same_layer = [footprint(p) for p in old if abs(p['top_m'] - b['top_m']) < .5]
        patches.append(footprint(b).difference(shapely.union_all(same_layer)))
    summary = {}
    for flight in FLIGHTS:
        cloud = extract(grid, poly.buffer(4), flight, point_source_ids=True)
        hits = np.zeros(len(cloud), bool)
        for patch, member in zip(patches, new):
            hits |= shapely.contains_xy(patch, *cloud[:, :2].T) & (abs(cloud[:, 2] - member['top_m']) <= .5)
        summary[flight] = dict(aligned_returns=int(hits.sum()),outside_part=int(
            (hits & ~shapely.contains_xy(poly, *cloud[:, :2].T)).sum()),strips=np.unique(cloud[hits,5]).tolist())
    return summary


if __name__ == '__main__':
    print(json.dumps(grade(*map(Path, sys.argv[1:])), indent=2))
