import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from benchmark_native import children_by_name, geometry_columns, once
from native_doe_north_portico import _native_blob, _value
from native_surveyed_eaves import grade, points, from_triangles
from surveyed_crossings import checksum
D=Path('build/berkeley-campus-detail')
dest=once(D/'ground-photo-campus-v11-verified')
archive=Path('build/campus-transferred-wall-ledges')
manifest=json.loads((archive/'manifest.json').read_bytes())
bytile={r['id']:r for r in manifest['tiles']}
owners={r['id']:r['owner'] for r in manifest['features']}
origin=np.array(manifest['assembled_origin_east_up_south_m'])
edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
fit=json.loads(Path('research/transfer/walking-facades/attached-ledges.json').read_bytes())
flight=np.load('build/wall-observability/evaluation_only_lidar.npz')
storage=children_by_name(ET.parse(dest).getroot())['ReplicatedStorage']
payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
meta=json.loads(_value(payload['manifest']).text)
arrays=children_by_name(payload['Geometry'])
hosts={}
fids=['w24025026','w24025427']
for fid in fids:
    rows=[r for r in meta['meshes'] if f'_{fid}_' in r['node'] and not r.get('collisionProxy')]
    print(fid,[r['node'] for r in rows],flush=True)
    hosts[fid]=from_triangles(np.concatenate([origin+(geometry_columns(r,_native_blob(arrays[r['key']]))[0]+r['center'])*.28 for r in rows]))
for fitrow in fit:
    eid=fitrow['edge']
    fid=eid.split('-')[0]
    if fid not in fids: continue
    print(fid,eid,edges[eid],flush=True)
    tile=owners[fid]
    glb=archive/'tiles'/f'{tile}.glb'
    node=f'{tile}_{eid.replace("-","_")}_transfer_ledge'
    arc=trimesh.load_scene(glb,process=False)
    if node not in arc.graph.nodes_geometry:
        print('not found',node,flush=True)
        continue
    mat,key=arc.graph[node]
    mesh=arc.geometry[key].copy().apply_transform(mat).apply_translation(origin+bytile[tile]['translation_in_assembled_m'])
    params,=fitrow['features']
    edge=edges[eid]
    quality=grade(hosts[fid],mesh,edge,params,flight[eid])
    s=np.linspace(params['start_m']+.1,params['end_m']-.1,24)
    p=points(edge,s,np.full(24,params['outward_m']*.55),np.full(24,params['height_m']+3.))
    combined=trimesh.util.concatenate([hosts[fid],mesh])
    h,ind,_=combined.ray.intersects_location(p,np.broadcast_to([0,-1,0],p.shape),multiple_hits=False)
    outset=np.array(edge['outward'])
    p=points(edge,s,np.full(24,3.5),np.full(24,params['height_m']-.05))
    h2,_,_=combined.ray.intersects_location(p,np.broadcast_to([-outset[0],0,-outset[1]],p.shape),multiple_hits=False)
    side=((h2[:,[0,2]]-edge['start'])@outset)
    print(tile,node,checksum(glb),params,quality,'top',np.count_nonzero(abs(h[:,1]-params['height_m'])<.005),'side',np.count_nonzero(abs(side-params['outward_m'])<.005),flush=True)
