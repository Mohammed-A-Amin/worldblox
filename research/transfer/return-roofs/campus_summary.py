"""Report campus geometry accuracy separately for prior trials and remaining buildings."""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).parent
trial = Path(sys.argv[1])
manifest = json.loads((trial/'manifest.json').read_bytes())
coverage = json.loads((root/'campus-coverage.json').read_bytes())
previous = set()
for filename in ['coverage.json','transfer-coverage.json']:
    previous.update(json.loads((root/filename).read_bytes()))
prefix = 'campus-risk' if '--risk' in sys.argv else 'campus-screened' if '--screened' in sys.argv else 'campus-gap' if '--fillgaps' in sys.argv else 'campus'
control,current = json.loads((root/f'{prefix}-grade.json').read_bytes()).values()
rows = []
for f in manifest['features']:
    fid = f['id']
    pieces = f['pieces']
    used = [p for p in pieces if 'planar_return_cells' in p]
    a,b = control[fid],current[fid]
    valid = a['valid']
    rows.append(dict(id=fid,name=f.get('name'),prior_trial=fid in previous,
                     pieces=len(pieces),screened=len(used),applied=sum('planar_fit_fallback' not in p for p in used),
                     pairs=valid,source_cells=coverage[fid]['primary']['plane_cells'],
                     before=a.get('mae_m'),after=b.get('mae_m'),
                     gain=a['mae_m']-b['mae_m'] if valid else None))

def summarize(group):
    graded = [r for r in group if r['pairs']]
    pairs = sum(r['pairs'] for r in graded)
    return dict(features=len(group),fitted=sum(bool(r['applied']) for r in group),
                fallback_only=sum(bool(r['screened']) and not r['applied'] for r in group),
                graded=len(graded),pairs=pairs,
                improved=sum(r['gain']>1e-6 for r in graded),worsened=sum(r['gain'] < -1e-6 for r in graded),
                equal=sum(abs(r['gain'])<=1e-6 for r in graded),
                pooled_mae_m=[sum(r[k]*r['pairs'] for r in graded)/pairs for k in ['before','after']],
                median_feature_mae_m=[float(np.median([r[k] for r in graded])) for k in ['before','after']])
summary = {k:summarize(group) for k,group in [('campus',rows),('new_sites',[r for r in rows if not r['prior_trial']]),
                                               ('new_sites_at_least_20_cells',[r for r in rows if not r['prior_trial'] and r['pairs']>=20])]}
summary['largest_regressions'] = sorted((r for r in rows if r['pairs'] and r['gain'] < -1e-6),key=lambda r:r['gain'])[:10]
summary['features']=rows
(root/f'{prefix}-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='features'},indent=2))
