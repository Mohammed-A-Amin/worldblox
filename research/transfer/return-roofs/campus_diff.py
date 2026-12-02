"""Check stable IDs, transforms and delivered geometry beyond the roof accuracy probes."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

a,b=[trimesh.load(Path(f)/'campus.glb',process=False) for f in sys.argv[1:]]
old,new=map(set,(a.graph.nodes_geometry,b.graph.nodes_geometry))
changed=[]
for name in sorted(old & new):
    left,i=a.graph[name];right,j=b.graph[name]
    p,q=a.geometry[i],b.geometry[j]
    if not all(np.array_equal(x,y) for x,y in [(left,right),(p.vertices,q.vertices),(p.faces,q.faces)]):
        changed.append(name)
receipt=dict(prior_nodes=len(old),current_nodes=len(new),added=sorted(new-old),lost=sorted(old-new),
             changed=len(changed),changed_building_shells=sum(n.endswith('_building') for n in changed),
             changed_other=[n for n in changed if not n.endswith('_building')])
Path(__file__).with_name('campus-mesh-diff.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(receipt)
