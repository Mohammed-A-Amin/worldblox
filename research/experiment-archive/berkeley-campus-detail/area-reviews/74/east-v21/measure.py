"""Measure the native west-creek stems and corresponding two-flight point cloud."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import json
import re

import laspy
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from audit_native_walls import read_manifest
from benchmark_native import load_place, geometry_columns, once
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, PRIMARY, REFERENCE, _intersects, _mercator

here=Path(__file__).resolve().parent
build=here.parents[2]/'ground-photo-campus-v21-verified'
origin=np.asarray(read_manifest(build)['assembled_origin_east_up_south_m'])
grid=Grid(read_manifest(build)['bounds_wsen'])
place=once(build); meta,_,blobs,_,_=load_place(place)
sources={}
components=defaultdict(list)
for info in meta['meshes']:
    key=info['node']; found=re.fullmatch(r'r0[123]_c0[678]_(bark|foliage)_\d+',key)
    if not found:
        continue
    kind=found[1]
    if kind=='foliage' and info['faces']<80:
        continue
    center=np.asarray(info['center'])
    corners=(geometry_columns(info,blobs[info['key']])[0].astype(float)+center)*.28+origin
    vertices,inverse=np.unique(corners.reshape(-1,3).round(6),axis=0,return_inverse=True)
    stock=trimesh.Trimesh(vertices,inverse.reshape(-1,3),process=False)
    expected=32 if kind=='bark' else 80
    for part in trimesh.graph.connected_components(stock.face_adjacency,nodes=np.arange(len(stock.faces)),min_len=expected):
        if len(part)!=expected:
            continue
        points=corners[part]
        low=points.min(axis=(0,1)); high=points.max(axis=(0,1)); xy=(high+low)[[0,2]]*.5
        if not (857<xy[0]<1275 and 231<xy[1]<570):
            continue
        identity=f"{key}:{info['chunk']}"
        sources[identity]=sha256(blobs[info['key']]).hexdigest()
        components[kind].append(dict(node=key,chunk=info['chunk'],lo=low.tolist(),hi=high.tolist(),xy=xy.tolist(),faces=part.tolist()))
c=components['foliage']; s=components['bark']; index=cKDTree([r['xy'] for r in c])
trees=[]
for row in s:
    matches=index.query_ball_point(row['xy'],.015)
    if len(matches)!=1:
        continue
    crown=c[matches[0]]
    if abs((row['hi'][1]-row['lo'][1])/(crown['hi'][1]-row['lo'][1])-.62)>.024:
        continue
    trees.append({'stem':row,'crown':crown})
print('stems',len(s),'crowns',len(c),'paired',len(trees),flush=True)
ll=grid.lonlat([857,1274],[568,226])
x,y=_mercator(*ll); bounds=(x[0],y[0],x[1],y[1])
for dataset in (PRIMARY,REFERENCE):
    cache=Path('.cache/worldblox/survey/raw')/dataset; cube=json.loads((cache/'ept.json').read_text())['bounds']
    hits=[]
    for p in sorted((cache/'ept-data').glob('*.laz')):
        if not _intersects(p.stem,bounds,cube):
            continue
        cloud=laspy.read(p); xy=np.array([np.asarray(cloud.x),np.asarray(cloud.y)])
        mask=((xy.T>np.array(bounds[:2]))&(xy.T<np.array(bounds[2:]))).all(axis=1)&~np.asarray(cloud.withheld,dtype=bool)
        if not mask.any():
            continue
        lon=np.degrees(xy[0][mask]/GEODETIC_RADIUS);lat=np.degrees(np.arctan(np.sinh(xy[1][mask]/GEODETIC_RADIUS)))
        east,south=grid.project(lon,lat)
        area=((east<1050)&(south<539))|((east>1015)&(south<425))
        hits.append(np.c_[east,south,np.asarray(cloud.z)[mask],np.asarray(cloud.classification)[mask]][area])
    a=np.concatenate(hits)
    np.save(here/(dataset+'.npy'),a)
    print(dataset,len(a),flush=True)
(here/'stock-tree-components.json').write_text(json.dumps({'origin':origin.tolist(),'trees':trees,'stock_signatures':sources,'all_packed_stems':[s['xy'] for s in components['bark']]},indent=2))
