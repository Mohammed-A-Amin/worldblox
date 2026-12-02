"""Grade each held observation once per building and optionally isolate newly covered plan area."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from part_roof_heights import FLIGHTS,mesh_heights
from grade_projection_transfer import top


def footprint(scene,nodes,p,origin):
    inside=np.zeros(len(p),bool)
    for n in nodes:
        if n not in scene.graph.nodes_geometry:continue
        tr,k=scene.graph[n];mesh=scene.geometry[k]
        xy=p[:,:2]-origin[[0,2]]-tr[[0,2],3]
        lo,hi=mesh.bounds[:,[0,2]];valid=((xy>=lo)&(xy<=hi)).all(axis=1)
        if valid.any():inside[valid]|=np.isfinite(mesh_heights(mesh,xy[valid]))
    return inside


def grade(base,out,cache,grades,*,include_original=False):
    rows=[r for r in json.loads(grades.read_bytes()) if r['installed']]
    manifest=json.loads((out/'manifest.json').read_bytes())
    result=[]
    for fid in sorted({r['id'] for r in rows}):
        group=[r for r in rows if r['id']==fid]
        tile=next(t for t in manifest['tiles'] if t['id']==group[0]['owner'])
        nodes=[tile['id']+'_'+r['key'] for r in group]
        off=np.array(manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        old,new=[trimesh.load_scene(d/tile['glb'],process=False) for d in (base,out)]
        p=np.load(cache/(fid+'-'+FLIGHTS[1]+'.npz'))['points']
        new_area=footprint(new,nodes,p,off)
        old_area=footprint(old,nodes,p,off)
        mask=(new_area|old_area) if include_original else (new_area&~old_area)
        p=p[mask]
        rec=dict(id=fid,name=group[0]['name'],returns=len(p))
        for key,scene in [('before',old),('after',new)]:
            if not len(p):continue
            err=abs(top(scene,p[:,:2],off)-p[:,2])
            rec[key]=dict(hits=int((err<=.25).sum()),absolute_error_sum=float(np.nansum(err)),missing=int(np.isnan(err).sum()))
        result.append(rec)
    return result


if __name__=='__main__':
    print(json.dumps(grade(*map(Path,sys.argv[1:])),indent=2))
