from pathlib import Path
import base64,hashlib,json
import numpy as np
from collections import defaultdict
from benchmark_native import geometry_columns,once
from audit_native_walls import streamed_values

D=Path(__file__).parent
root=D.parents[1]
HOST='r04_c03_w24025430_0_0_0_building'
O=np.asarray([783.0683062573597,57.,405.1282866519269])
source=json.loads((D/'review.json').read_bytes())
frame=source['extent_m']
S,A,N=(np.asarray(frame[k]) for k in ('start_east_south','axis_south_to_north_east_south','outward_east_south'))
for label in ['ground-photo-campus','ground-photo-campus-v19-verified']:
 p=once(root/label)
 meta=json.loads(p.with_name('conversion.json').read_bytes())
 rows={r['key']:r for r in meta['meshes'] if r['node'] in ['Collision-'+HOST,HOST+'-wall-finish']}
 d=defaultdict(list)
 for (_,k,c),v in streamed_values(p,{'Geometry'},keys=rows):d[k].append((c,v))
 for k,r in rows.items():
  data=base64.b64decode(''.join(v for c,v in sorted(d[k])),validate=True)
  print(label,r['node'],r['faces'],hashlib.sha256(data).hexdigest(),r['center'],flush=True)
 for (kind,*_),raw in streamed_values(p,{'LocalFacadePlacements','FacadeBatches'}):
  p0=json.loads(raw)
  for m in p0['modules'] if isinstance(p0,dict) else p0:
   if m['feature']!='w24025430': continue
   x,y,z=np.asarray(m['xyz'])+O
   s=np.array([x,z])-S
   if (-.1<s@A<44.5) and abs(s@N)<.30 and 78.8<y<83.5:
    print(m['id'],m['wall'],np.round([s@A,y,s@N],4),flush=True)
