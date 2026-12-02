"""Check which delivered objects changed, then summarize independent roof errors."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

before, after = map(Path,sys.argv[1:])
scenes = [trimesh.load(p/'campus.glb',process=False) for p in (before,after)]
left,right = scenes
assert set(left.graph.nodes_geometry) == set(right.graph.nodes_geometry)
changed=[]
for node in left.graph.nodes_geometry:
    a,i=left.graph[node]; b,j=right.graph[node]
    l,r=left.geometry[i],right.geometry[j]
    if not all(np.array_equal(x,y) for x,y in [(a,b),(l.faces,r.faces),(l.vertices,r.vertices)]):
        changed.append(node)
root=Path(__file__).parent
control,candidate=json.loads((root/'transfer-preserve-grade.json').read_bytes()).values()
ids=list(control)
n=sum(control[k]['valid'] for k in ids)
delta=np.array([control[k]['mae_m']-candidate[k]['mae_m'] for k in ids])
report=dict(changed_vs_unguarded=changed,pairs=n,features=len(ids),improved=int((delta>0).sum()),
            unchanged=int((delta==0).sum()),worsened=int((delta<0).sum()),
            pooled_mae_m=[sum(d[k]['valid']*d[k]['mae_m'] for k in ids)/n for d in (control,candidate)],
            median_feature_mae_m=[float(np.median([d[k]['mae_m'] for k in ids])) for d in (control,candidate)])
(root/'transfer-fallback.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
