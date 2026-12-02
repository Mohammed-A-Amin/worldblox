"""Count candidate openings supported separately by both acquisition strips."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from pulse_crossings import strip_observations
from part_roof_heights import FLIGHTS


def counts(points, size, offset):
    return Counter(map(tuple, np.floor((points - offset)/size).astype(int)))


def run():
    d=Path('build/li-ka-roof-returns')
    fit=json.loads(Path('research/transfer/entrance-relief/pulse-roof-surface.json').read_bytes())
    outline=shapely.from_wkb((d/'pulse-upper-outline.wkb').read_bytes())
    acquisitions=[strip_observations(np.load(d/(flight+'-pulse.npz'))['points'],np.array(fit['origin']),np.array(fit['plane']),outline) for flight in FLIGHTS]
    rows=[]
    for size in [.5,1.]:
        for offset in [(0,0),(.5,0),(0,.5),(.5,.5)]:
            def tally(strip):
                return [counts(points,size,np.array(offset)*size) for points in strip]
            primary=[tally(a) for a in acquisitions[0].values()]
            held=[tally(a) for a in acquisitions[1].values()]
            covered=[{c for c in h.keys()|m.keys() if h[c]+m[c]>=4} for h,m in primary]
            if len(covered)<2:
                raise ValueError('Need multiple primary strips')
            common=set.intersection(*covered)
            candidates=[c for c in common if all(m[c]>=3*(h[c]) for h,m in primary)]
            rows.append(dict(size_m=size,offset_frac=offset,comparable_cells=len(common),gap_cells=len(candidates),
                             held_upper_hits=sum(h[c] for h,_ in held for c in candidates),
                             held_misses=sum(m[c] for _,m in held for c in candidates),
                             maximum_shared_miss_fraction=max((min(m[c]/(h[c]+m[c]) for h,m in primary) for c in common),default=None)))
    return dict(strips=[{k:[len(a),len(b)] for k,(a,b) in acq.items()} for acq in acquisitions],trials=rows)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
