"""Count survey returns near a stereo opening and its surrounding wall."""
import argparse
import json
from pathlib import Path

import numpy as np

from worldblox.grid import Grid
from worldblox.mapdata import load_map


def measure(cloud, edge, params):
    start, end = edge
    axis = (end - start) / np.linalg.norm(end - start)
    normal = np.array([axis[1], -axis[0]])
    x, y, depth, width, height = params
    delta = cloud[:, :2] - start
    station, offset = delta @ axis, delta @ normal
    side = abs(station - x) - width / 2
    top = abs(cloud[:, 2] - y) - height / 2
    margin = np.maximum(side, top)
    segment = (station >= 0) & (station <= np.linalg.norm(end - start))
    results = {}
    for name, mask in [('interior', margin < -.08), ('perimeter', (margin >= .08) & (margin <= .48))]:
        selected = segment & mask & (abs(offset) < 1.8)
        d = offset[selected]
        results[name] = dict(returns=len(d), near_stereo=int(sum(abs(d-depth) <= .12)),
                             near_map=int(sum(abs(d) <= .12)),
                             depth_quantiles_m=np.quantile(d, [.1, .5, .9]).tolist() if len(d) else [])
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'fits', 'primary', 'older', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--feature', required=True)
    parser.add_argument('--edge', type=int, required=True)
    args = parser.parse_args()
    grid = Grid(json.loads(args.manifest.read_text())['bounds_wsen'])
    footprints = load_map(grid, Path('.cache/osm'))[0]
    poly = next(p for fid, p, _ in footprints if fid == args.feature)
    edge = np.asarray(poly.exterior.coords)[args.edge:args.edge+2]
    fits = [r['refined_params'] for r in json.loads(args.fits.read_text()) if r['third_max_iou'] >= .65]
    rows = {name: [measure(np.load(path, mmap_mode='r'), edge, p) for p in fits]
            for name, path in [('primary', args.primary), ('older', args.older)]}
    args.output.write_text(json.dumps(dict(feature=args.feature, edge=args.edge, fits=fits, samples=rows), indent=2) + '\n')
