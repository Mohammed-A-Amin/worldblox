"""Test boundary-supported outline translation using only the newer flight for selection."""
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry.polygon import orient

from observe import outlines
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def edge_probes(poly):
    ring = np.asarray(orient(poly.simplify(.15), sign=1).exterior.coords)
    inside, outside, sides = [], [], []
    for side, (a, b) in enumerate(zip(ring[:-1], ring[1:])):
        length = np.linalg.norm(b-a)
        if length < 1:
            continue
        direction = (b-a)/length
        inward = np.array([-direction[1],direction[0]])
        for offset in np.arange(.5, length-.25, .75):
            pos = a + offset*direction
            inside.append(pos + .85*inward)
            outside.append(pos - .85*inward)
            sides.append(side)
    return np.array(inside), np.array(outside), np.array(sides)


def contrasts(sample, probes, displacement):
    inside, outside, sides = probes
    if not len(inside):
        return []
    diff = sample(*(inside+displacement).T) - sample(*(outside+displacement).T)
    return [float(np.median(v)) for side in np.unique(sides)
            if len(v := diff[(sides == side) & np.isfinite(diff)]) >= 2]


def score(values):
    return np.median(values) if len(values) >= 3 else -np.inf


folder = Path(sys.argv[1])
meta = json.loads((folder/'manifest.json').read_bytes())
grid = Grid(meta['bounds_wsen'])
survey = prepare_survey(grid, Path('.cache/worldblox'), source='alameda')
sources = json.loads((folder/'sources.json').read_bytes())['map']['responses_sha256']
report = {}
for fid, polygon, tags in outlines(grid, sources):
    probes = edge_probes(polygon)
    offsets = [(x,z) for x in np.arange(-2,2.1,.5) for z in np.arange(-2,2.1,.5)]
    def objective(delta):
        return score(contrasts(survey.surface, probes, delta)) - .15*np.linalg.norm(delta)
    delta = max(offsets, key=lambda d: (objective(d),-np.linalg.norm(d)))
    candidates = {}
    for label, move in [('original',(0,0)),('selected',delta)]:
        candidates[label] = {flight: contrasts(sample, probes, move) for flight,sample in
                             [('newer',survey.surface),('older',survey.reference_surface)]}
    report[fid] = dict(position_flag='fixme' in tags, shift_m=delta, edges=candidates)
out = Path(__file__).with_name('edge-trial.json')
out.write_text(json.dumps(report, indent=2)+'\n')
for fid, row in report.items():
    print(fid,row['position_flag'],row['shift_m'],
          [(k,round(score(v['older']),2)) for k,v in row['edges'].items()])
