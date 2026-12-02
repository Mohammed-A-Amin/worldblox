"""Distinguish mesh error from height differences between flights at nearby returns."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

root=Path(__file__).parent
control,trial=json.loads((root/'guarded-geometry-grade.json').read_bytes())['results'].values()
a,b=json.loads((root/'primary-geometry-grade.json').read_bytes())['results'].values()
folder=next(Path('build').glob('*preserve-guard-batch-trim-endfit-shortflight-risk'))
fits=json.loads((folder/'flight-profiles.json').read_bytes())
rows={}
for fid in sorted(set(fits)&set(control)):
    cache=Path('.cache/flight-transfer')
    p,r=[np.load(cache/f'{fid}-{role}.npy') for role in ('primary','reference')]
    d,idx=cKDTree(p[:,:2]).query(r[:,:2])
    near=d<=.12
    dz=p[idx[near],2]-r[near,2]
    rows[fid]=dict(pairs=len(dz),median_survey_difference_m=float(np.median(dz)) if len(dz) else None,
                   primary_gain_m=a[fid]['mae_m']-b[fid]['mae_m'],
                   older_gain_m=control[fid]['mae_m']-trial[fid]['mae_m'])
(root/'flight-transfer-diagnosis.json').write_text(json.dumps(rows,indent=2)+'\n')
print('rejected by primary',[(k,round(v['primary_gain_m'],3),round(v['older_gain_m'],3)) for k,v in rows.items() if v['primary_gain_m']<=0])
print('other older regressions',[(k,round(v['primary_gain_m'],3),round(v['older_gain_m'],3),v['median_survey_difference_m']) for k,v in rows.items() if v['primary_gain_m']>0 and v['older_gain_m']<0])
