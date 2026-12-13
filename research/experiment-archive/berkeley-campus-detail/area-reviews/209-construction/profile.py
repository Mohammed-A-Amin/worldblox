import json
import numpy as np
from probe import IDS, HERE, FLIGHTS

for pid in IDS:
    r=json.loads((HERE/f'{pid}-probe.json').read_bytes())
    print(pid, r['centerline'])
    clouds=[np.load(HERE/f'{pid}-{f}.npz')['points'] for f in FLIGHTS]
    for j,s in enumerate(r['stations']):
        if s < -1.55 or s > r['length_m']+1.55: continue
        print(f'{s:5.2f}',[(h[0], h[1], h[2]) for h in r['hits'][j*9+4]],end=' ')
        for cloud in clouds:
            st,o,z,c=cloud.T
            mask=(abs(st-s)<.25)&(abs(o)<1.3)
            sel=np.flatnonzero(mask)[np.argsort(z[mask])]
            groups=np.split(sel,np.flatnonzero(np.diff(z[sel])>.20)+1)
            print([(round(np.median(z[g]),2),len(g), '/'.join(str(int(a)) for a in np.unique(c[g]))) for g in groups if len(g) and (min(z[g])<110)],end=' ')
        print()
