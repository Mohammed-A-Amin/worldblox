"""Survey all elevation layers along the mapped stair without a terrain-height cutoff."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from returns_fit import extract
from worldblox.grid import Grid


def layers():
    root = Path(__file__).parent
    stair = json.loads((root / 'evans-stair-ownership.json').read_bytes())
    line = LineString(stair['ends'])
    a, b = np.asarray(line.coords)
    flights = {}
    for flight in stair['treads'][0]['observations']:
        pts = extract(Grid(), line.buffer(stair['width_m']/2,cap_style='flat'), flight,
                      classes=(0,1,2,6,8), point_source_ids=True)
        pts = pts[pts[:,3] == pts[:,4]]
        station = ((pts[:,:2]-a) @ (b-a))/line.length**2
        groups = []
        for i in range(stair['count']):
            sample = pts[(station >= i/stair['count']) & (station < (i+1)/stair['count'])]
            ordered = sample[np.argsort(sample[:,2])]
            runs = np.split(ordered, np.where(np.diff(ordered[:,2]) > .18)[0]+1)
            groups.append([dict(n=len(r),z=float(np.median(r[:,2])),span=np.ptp(r[:,:3],axis=0).round(3).tolist(),
                                strips=np.unique(r[:,5]).astype(int).tolist()) for r in runs if len(r)])
        flights[flight] = groups
    return flights


if __name__ == '__main__':print(json.dumps(layers(),indent=2))
