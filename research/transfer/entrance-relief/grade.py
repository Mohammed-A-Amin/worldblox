"""Probe mapped entrance recesses and adjacent uncut wall in the exported campus shells."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('base',type=Path)
parser.add_argument('trial',type=Path)
args=parser.parse_args()
def manifest(path):
    return json.loads((path/'manifest.json').read_bytes())

meta=manifest(args.trial)
features=meta['features']
records=[]
for f in features:
    for k,piece in enumerate(f['pieces']):
        for rec in piece.get('mapped_access_points',[]):
            records.append((f,k,rec))
out={'recess_records':len(records),'buildings':len({f['id'] for f,k,d in records}),'variants':{}}
raw={}
for folder in (args.base,args.trial):
    model=trimesh.load(folder/'campus.glb',process=False)
    origin=np.asarray(manifest(folder)['assembled_origin_east_up_south_m'])
    shells={}
    readings=[]
    for f,k,d in records:
        prefix=f['owner']+'_'+f['id'].replace(':','_')+'_'+str(k)+'_'
        if prefix not in shells:
            parts=[]
            for node in model.graph.nodes_geometry:
                if not node.startswith(prefix) or not node.endswith('_building'):
                    continue
                t,key=model.graph[node];mesh=model.geometry[key].copy()
                mesh.apply_transform(t);mesh.apply_translation(origin);parts.append(mesh)
            if not parts:
                raise RuntimeError(prefix)
            shells[prefix]=trimesh.util.concatenate(parts)
        mesh=shells[prefix]
        xz=np.array(d['east_south_m']); n=np.array(d['normal_east_south']);axis=n[::-1]*[-1,1]
        width=d['width_m'];h=d['height_m'];grade=d['threshold_elevation_m']
        offsets=[(-.3*width,.3*h),(0,.5*h),(.3*width,.7*h),(-.5*width-.15,.5*h),(.5*width+.15,.5*h),(0,h+.15)]
        pts=np.array([[*(xz+a*axis+.60*n),grade+y] for a,y in offsets])[:,[0,2,1]]
        dirs=np.tile([-n[0],0,-n[1]],(len(pts),1))
        hits,ids,_=mesh.ray.intersects_location(pts,dirs,multiple_hits=False)
        depth=np.full(6,np.nan);depth[ids]=((hits-pts[ids])*dirs[ids]).sum(axis=1)-.60
        readings.append(depth)
    raw[folder.name]=np.array(readings).reshape(-1,6)
    a=raw[folder.name]
    out['variants'][folder.name]=dict(inside_probes=int(a[:,:3].size),inside_back_at_16cm=int((abs(a[:,:3]-.16)<.01).sum()),
        flank_probes=int(a[:,3:].size),flank_at_original_wall=int((abs(a[:,3:])<.01).sum()),all_six_pass=int(((abs(a[:,:3]-.16)<.01).all(axis=1)&(abs(a[:,3:])<.01).all(axis=1)).sum()))
if records:
    ids=np.argsort([d['osm_node'] for _,_,d in records]);f,k,d=records[ids[len(ids)//2]]
    xy=np.asarray(d['east_south_m']);n=np.asarray(d['normal_east_south']);axis=n[::-1]*[-1,1]
    eye=xy+3.8*n+axis*.8
    v=dict(name=f['name'] or f['id'],osm_node=d['osm_node'],eye=([eye[0],d['threshold_elevation_m']+1.65,eye[1]]-origin).tolist(),
           target=([xy[0],d['threshold_elevation_m']+1.2,xy[1]]-origin).tolist())
    (args.trial/'cameras.json').write_text(json.dumps([v],indent=2)+'\n')
    out['camera']=v
Path(__file__).with_name(args.trial.name.split('-')[0]+'.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
