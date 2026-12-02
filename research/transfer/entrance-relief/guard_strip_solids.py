"""Veto a roof update if it moves underside vertices or collapses a surface after serialization."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from magnes_eave import RoofAssembly
from package_strip_transfer import package

base,trial,out=map(Path,sys.argv[1:4])
folder=Path(__file__).parent
rows=sum([json.loads((folder/f'roof-strip-{key}.json').read_bytes()) for key in ('transfer','expanded')],[])
old,new=[trimesh.load_scene(p/'campus.glb',process=False) for p in (base,trial)]
raw=RoofAssembly((base/'campus.glb').read_bytes())
for r in rows:
    if not r.get('vertices_changed'):continue
    node=r['node'];_,k=old.graph[node];a=old.geometry[k];_,k=new.graph[node];b=new.geometry[k]
    ids=np.unique(a.faces[a.face_normals[:,1]<-1e-6])
    copy=b.copy();copy.merge_vertices(merge_tex=True,merge_norm=True)
    reasons=[]
    if np.any(abs(a.vertices[ids,1]-b.vertices[ids,1])>.0001):reasons.append('underside moved')
    if (not copy.is_watertight or not copy.is_winding_consistent or
        np.any((a.area_faces>1e-9)&(b.area_faces<1e-10))):reasons.append('collapsed or open surface')
    if reasons:
        r.update(veto=reasons,vertices_changed=0,reopened_mae_m=r['base_mae_m'])
        continue
    prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
    raw._append_vec3(prim,'POSITION',b.vertices)
out.mkdir();raw.write(out/'campus.glb');report=folder/'roof-strip-solid-guard.json';report.write_text(json.dumps(rows,indent=2)+'\n')
package(base,out,report)
