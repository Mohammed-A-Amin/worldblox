"""Restore the surveyed International House dome skin to the native visual scene."""
import json
from pathlib import Path
import re

import numpy as np
import shapely
import trimesh

from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import FOLDER, NAME_END, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits
from returns_fit import extract
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'ground-photo-campus-v21-verified'
DEST=HERE/'Berkeley - Restored I-House Dome.rbxlx'
HOST='r04_c09_w1013176579_0_0_0_building'
VISIBLE=HOST+'-roof-finish'
RELEVANT=(HOST,'r04_c09_r945393.0','r04_c09_w1013176579')


def shape(row, arrays, scale, origin):
    pts=(geometry_columns(row,arrays[row['key']])[0].astype(float)+row['center'])*scale+origin
    q=pts.reshape(-1,3)
    return trimesh.Trimesh(q,np.arange(len(q)).reshape(-1,3),process=False)


def score(top,y):
    hit=np.isfinite(top)
    return {'points':len(y),'visible_hits':int(hit.sum()),
            'mae_m':float(np.mean(abs(top[hit]-y[hit]))) if hit.any() else None}


def main():
    source=once(BASE)
    geo=read(BASE/'Rebuilt/geometry/manifest.json')
    origin=np.asarray(geo['assembled_origin_east_up_south_m'])
    grid=Grid(geo['bounds_wsen'])
    spec=next(r for r in read(BASE/'Generation evidence.json')['campus_refinement']['specialty_buildings']['edits'] if r['feature']=='w1013176579')
    assert spec['classification']=='mapped rooftop dome' and spec['surveyed_skin_preserved']
    shapes,_,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    poly=next(poly for key,poly,_ in shapes if key=='w1013176579')
    info,_,arrays,_,_=load_place(source)
    scale=info['metersPerStud']
    host,=[r for r in info['meshes'] if r['node']==HOST]
    if not host['collisionProxy'] or not host['walkable'] or len(host['counts'])!=4:
        raise ValueError('The native dome is not the expected hidden colored skin')
    dome=shape(host,arrays,scale,origin)
    current=trimesh.util.concatenate([shape(r,arrays,scale,origin) for r in info['meshes']
                                  if r['node'].startswith(RELEVANT) and not r.get('collisionProxy')])
    grade={}
    for year,ds in [('newer','CA_AlamedaCo_3_2021'),('independent','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        cloud=extract(grid,poly.buffer(-.22),ds,classes=(1,2,6))
        level=mesh_heights(dome,cloud[:,:2])
        # The source rectangle above the roof contains facade noise. Use the
        # supported mapped part interior and its observed elevation span.
        hit=np.isfinite(level) & (cloud[:,2]>152.3)&(cloud[:,2]<158.5)
        cloud,level=cloud[hit],level[hit]
        old=mesh_heights(current,cloud[:,:2])
        new=np.fmax(level,old)
        if len(cloud)<12:
            raise ValueError('Survey did not support the exterior of this dome')
        b,a=score(old,cloud[:,2]),score(new,cloud[:,2])
        if a['mae_m']>.65 or (b['mae_m'] is not None and b['mae_m']-a['mae_m']<1.0):
            raise ValueError(f'The hidden surveyed skin is inconsistent with visible returns {b} / {a}')
        grade[year]={'before':b,'after':a}
    with open_mapping(source) as data:
        x,y,p=field(data,'manifest')
        key='ihouse-visible-surveyed-dome'
        p['meshes'].append({**host,'key':key,'node':VISIBLE,'walkable':False,'collisionProxy':False})
        p['triangles']+=host['faces']
        binary=group_bytes(data,'Geometry',host['key'])
        old=FOLDER+host['key'].encode()+NAME_END
        if not binary.startswith(old):
            raise ValueError('Native dome geometry block has unexpected name')
        new=FOLDER+key.encode()+NAME_END+binary[len(old):]
        a=folder_body(data,'Geometry')
        write_with_edits(data,DEST,[(x,y,serialized(p)),(a,a,new)])
    _,decoded=next(streamed_values(DEST,{'manifest'}))
    result=json.loads(decoded)
    with open_mapping(DEST) as data:
        assert group_bytes(data,'Geometry',key)[len(FOLDER)+len(key)+len(NAME_END):]==binary[len(old):]
        assert next(r for r in result['meshes'] if r['key']==host['key'])==host
    proof={'status':'verified','feature':'w1013176579','survey_points':grade,'faces_visible':host['faces'],
           'unchanged_collider':host['node'],'surface_source':'Original independently reconstructed LiDAR dome mesh',
           'limits':'Original survey-derived form and baked colors retained. Painting color remains approximate.',
           'merge_spec':{'key':'ihouse-visible-surveyed-dome','baseline':str(source),'patch':str(DEST),
                         'patch_sha256':checksum(DEST),'nodes':'^'+re.escape(VISIBLE)+'$'}}
    write_json(HERE/'receipt.json',proof)
    print(grade,flush=True)


if __name__=='__main__':
    main()
