"""Match only whole native generic trunk/crown pairs to unique Berkleaf stem locations."""
from collections import Counter, defaultdict
from pathlib import Path
import re, sys

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from audit_native_walls import read_manifest
from benchmark_native import geometry_columns, load_place, once, read
from surveyed_crossings import checksum
from worldblox.export import write_json
from worldblox.grid import Grid

here=Path(__file__).resolve().parent
root=here.parents[1]
build=root/(sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v8-verified')
place=once(build); source=read_manifest(build); origin=np.asarray(source['assembled_origin_east_up_south_m'])
grid=Grid(source['bounds_wsen']);meta,_,blobs,_,_=load_place(place)

rows=[e['attributes'] for e in read(here/'layer31-tree-measurements.json')]
ids=Counter(row['Tree_ID'] for row in rows)
rows=[r for r in rows if ids[r['Tree_ID']]==1 and r['F__of_Trunks']==1 and r['Exact_Height']>9 and r['Exact_DBH']>1]
xy=np.asarray(grid.project(*np.transpose([(r['Longitude'],r['Latitude']) for r in rows]))).T
inventory=cKDTree(xy)
recognize=re.compile(r'^r\d+_c\d+_(bark|foliage)_\d+$')


def exact_components(info,wanted):
    region=(geometry_columns(info,blobs[info['key']])[0].astype(float)+info['center'])*meta['metersPerStud']+origin
    pts, inverse=np.unique(region.reshape(-1,3).round(6),axis=0,return_inverse=True)
    mesh=trimesh.Trimesh(pts,inverse.reshape(-1,3),process=False)
    items=trimesh.graph.connected_components(mesh.face_adjacency,nodes=np.arange(len(mesh.faces)),min_len=wanted)
    for part in items:
        if len(part)!=wanted: continue
        low=region[part].min(axis=(0,1)); high=region[part].max(axis=(0,1))
        middle=.5*(low+high)
        if part.size and np.ptp(region[part].reshape(-1,3),axis=0).min()>.04:
            yield {'node':info['node'],'chunk':info['chunk'],'faces':part.tolist(),'center':middle[[0,2]],'low':low,'high':high}

components=defaultdict(list)
for row in meta['meshes']:
    got=recognize.fullmatch(row['node'])
    if not got: continue
    kind=got[1]; count=32 if kind=='bark' else 80
    components[kind].extend(exact_components(row,count))
canopy=components['foliage']; trunk=components['bark']
print('whole components',len(trunk),len(canopy),flush=True)
crown_tree=cKDTree([part['center'] for part in canopy]); trunk_tree=cKDTree([p['center'] for p in trunk]); candidates=[]
for stem in trunk:
    close=inventory.query_ball_point(stem['center'],.35)
    if len(close)!=1: continue
    index,=close
    if len(trunk_tree.query_ball_point(xy[index],.5))!=1: continue
    exact=crown_tree.query_ball_point(stem['center'],.018)
    if len(exact)!=1: continue
    top=canopy[exact[0]]
    if top['node'][:7]!=stem['node'][:7]: continue
    # Stock shapes have stable trunk-to-crown placement. Reject leaf-only unrelated nearby content.
    model_h=top['high'][1]-stem['low'][1]; body_h=stem['high'][1]-stem['low'][1]
    if abs(body_h/model_h-.62)>.045: continue
    row=rows[index]; target_h=row['Exact_Height']*.3048; target_d=row['Exact_DBH']*.0254
    old_d=max((stem['high']-stem['low'])[[0,2]])
    if abs(model_h-target_h)<max(.7,.12*model_h) and abs(target_d-old_d)<.12: continue
    if not 3.0<target_h<42 or not .05<target_d<1.65: continue
    candidates.append({'id':row['Tree_ID'],'location':row['Location'],'botanical':row['Botanical'],'common':row['Common'],
        'inventory_xy':xy[index].tolist(),'packed_xy':stem['center'].tolist(),'stem_error_m':float(np.linalg.norm(xy[index]-stem['center'])),
        'old_height_m':float(model_h),'measured_height_m':float(target_h),'old_trunk_width_m':float(old_d),'measured_dbh_m':float(target_d),
        'old_crown_bottom_navd88_m':float(top['low'][1]),'stem_floor_navd88_m':float(stem['low'][1]),
        'stem':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stem.items()},
        'crown':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in top.items()}})
candidates.sort(key=lambda r:r['stem_error_m'])
print('unique exact meaningful pairs',len(candidates),flush=True)
print([(r['id'],r['location'],round(r['stem_error_m'],3),round(r['old_height_m'],2),round(r['measured_height_m'],2)) for r in candidates],flush=True)
write_json(here/'existing-tree-matches.json',{'place_sha256':checksum(place),'packed_trunk_components':len(trunk),'packed_crown_components':len(canopy),'candidates':candidates})
