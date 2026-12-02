"""Summarize common exported roof samples on the frozen transfer buildings."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
coverage = json.loads((root/'transfer-coverage.json').read_bytes())
base,trial = json.loads((root/'transfer-grade.json').read_bytes()).values()
first_base,first_trial = json.loads((root/'transfer-dsm.json').read_bytes())['reports'].values()
manifest = json.loads(next(Path('build').glob('berkeley-*returnplanes-transfer/manifest.json')).read_bytes())
eligible = {f['id'] for f in manifest['features'] if any('planar_return_cells' in p for p in f['pieces'])}
rows = []
for fid in coverage:
    a,b = base[fid],trial[fid]
    if a['valid'] != b['valid']:
        raise ValueError(f'Unequal sample coverage at {fid}')
    if not a['valid']:
        continue
    src,dst = first_base['feature_mae_m'], first_trial['feature_mae_m']
    rows.append(dict(id=fid,name=coverage[fid]['primary']['name'],fitted=fid in eligible,
        pairs=a['valid'],before=a['mae_m'],after=b['mae_m'],
        first_return_gain_m=src[fid]-dst[fid] if fid in src and fid in dst else None))
n=sum(r['pairs'] for r in rows)
active = [r for r in rows if r['fitted']]
summary = dict(selected=len(coverage),fitted=len(eligible),graded=len(rows),pairs=n,
    improved=sum(r['after']<r['before'] for r in active),worsened=sum(r['after']>r['before'] for r in active),
    sample_weighted_mae_m=[sum(r[k]*r['pairs'] for r in rows)/n for k in ('before','after')],
    feature_median_mae_m=[float(np.median([r[k] for r in rows])) for k in ('before','after')],
    rows=rows)
(root/'transfer-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:v for k,v in summary.items() if k!='rows'})
