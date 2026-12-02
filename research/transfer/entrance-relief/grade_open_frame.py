"""Check per-flight echo coverage and plan area of each complete frame candidate."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from frame_extension_grade import footprint
from part_roof_heights import FLIGHTS


def grade(files):
    points = np.load(Path('build/li-ka-roof-returns') / ('w669491486-' + FLIGHTS[1] + '.npz'))['points']
    results = {}
    for path in files:
        candidate = json.loads(path.read_text())
        members = candidate['members']
        upper = points[points[:, 2] > candidate['selection']['split_m']]
        sites = np.floor(upper[:, [0, 1, 2]] * 2).astype(int)
        hits = np.zeros(len(upper), bool)
        first = points[points[:, 3] == 1]
        crossings = np.zeros(len(first), bool)
        for member in members:
            crossings |= shapely.contains_xy(footprint(member), *first[:, :2].T) & (first[:, 2] < member['top_m'] - .5)
            hits |= shapely.contains_xy(footprint(member), *upper[:, :2].T) & (abs(upper[:, 2] - member['top_m']) <= .5)
        area = sum(shapely.union_all([footprint(p) for p in members if abs(p['top_m'] - level)<.5]).area
                   for level in candidate['selection']['upper_levels_m'])
        results[path.stem] = dict(members=len(members),hits=int(hits.sum()),upper=len(upper),
                                  cells_hit=len(np.unique(sites[hits],axis=0)),cells=len(np.unique(sites,axis=0)),
                                  distinct_footprint_m2_by_layer=area, first_returns_below_in_plan=int(crossings.sum()),
                                  first_returns=len(first))
    return results


if __name__ == '__main__':
    print(json.dumps(grade(map(Path, sys.argv[1:])), indent=2))
