"""Rebuild the surveyed Tan Hall north arcade in its native campus wall."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FEATURE='w24024503'
EDGE=FEATURE+'-e0002'
HOST='r01_c06_w24024503_0_0_0_building'
WALL=HOST+'-wall-finish'
COLLISION='Collision-'+HOST
ORIGIN=np.asarray([783.0683062573597,57.,405.1282866519269])
SCALE=.28
FRONT=-2.475
BACK=-6.55
FLOOR=106.58
HEAD=110.85
LO,HI=.12,22.74
BOTTOM=FLOOR-.12
PIERS=((3.48,4.39),(9.43,10.40),(15.51,16.43),(21.47,22.43))
BAYS=tuple((left[1],right[0]) for left,right in zip(PIERS,PIERS[1:]))
SOURCE_FILES={
    'north-full.jpg':'d68f3fc4ade5bdffb27273ab8fb08b0db1c709c14573f8fcffd59c34eaa51157',
    '2021.jpg':'7abdd7fad93be8d0c184b35365a1065c25f7994eb1fd0c3955167a3b82d6c62c',
    'survey/primary_lidar.npy':'442eefd84c8935aa46576e3237d683935a404fd1ae2aba879e70ddb896d1c913',
    'survey/evaluation_only_lidar.npy':'0a1de395798f6b916308c8039599b4d1009c64dd79aefefaa259bba44eb7bf65',
}
PALE=(188,183,166,255)
WALL_BACKING=(143,140,126,255)
SOFFIT=(130,127,115,255)
STONE_LINE=(114,113,102,255)
WOOD=(109,106,98,255)
BLACK=(39,47,46,255)
BRICK=(121,82,67,255)


def _profile(edge):
    start, along, outward=(np.asarray(edge[key]) for key in ('start','axis','outward'))
    matrix=np.eye(4)
    matrix[:3,0]=[along[0],0,along[1]]
    matrix[:3,2]=[outward[0],0,outward[1]]
    matrix[:3,3]=[start[0],0,start[1]]-ORIGIN
    return matrix


def _clip(row, raw, local, scope):
    source=geometry_columns(row,raw)
    values=(source[0]+row['center'])*SCALE
    projected=trimesh.transform_points(values.reshape(-1,3),local).reshape(-1,3,3)
    result=[[] for _ in source]
    removed=0.
    for i, triangle in enumerate(projected):
        points=triangle[:,:2]
        if np.max(np.abs(triangle[:,2]))>.30 or not shapely.box(*np.r_[points.min(axis=0),points.max(axis=0)]).intersects(scope):
            for dest,col in zip(result,source):
                dest.append(col[i])
            continue
        shape=shapely.Polygon(points)
        if shape.area<1e-8:
            if all(scope.covers(shapely.Point(xy)) for xy in points):
                continue
            for dest,col in zip(result,source):
                dest.append(col[i])
            continue
        rest=shape.difference(scope)
        removed+=shape.area-rest.area
        if shapely.equals(rest,shape):
            for dest,col in zip(result,source):
                dest.append(col[i])
            continue
        control=np.vstack([points.T,np.ones(3)])
        for face in shapely.constrained_delaunay_triangles(rest).geoms:
            xy=np.asarray(face.exterior.coords)[:3]
            if face.exterior.is_ccw!=shape.exterior.is_ccw:
                xy=xy[::-1]
            weights=np.linalg.solve(control,np.vstack([xy.T,np.ones(3)])).T
            for dest,col in zip(result,source):
                dest.append(weights@col[i])
    columns=[np.asarray(v) for v in result]
    fields=[(columns[i],'<f4') for i in range(3)]
    if len(columns)==4:
        fields.append((np.rint(columns[3]).clip(0,255),'u1'))
    blob,counts=pack_corners(fields)
    return {**row,'faces':len(columns[0]),'counts':counts},blob,removed


def _box(a,b,color):
    mesh=trimesh.creation.box(np.subtract(b,a))
    mesh.apply_translation((np.asarray(a)+b)*.5)
    mesh.visual.vertex_colors=np.tile(color,(len(mesh.vertices),1))
    return mesh


def _detail():
    pieces=[]
    supports=[]
    x1=FRONT-.77
    for a,b in [(LO,PIERS[0][0]),*PIERS,(PIERS[-1][1],HI)]:
        part=_box([a,BOTTOM,x1],[b,HEAD,FRONT],PALE)
        pieces.append(part)
        supports.append(part)
    # The front fascia ties back to the older upper wall. Below it the
    # continuous three-bay void ends at the photographed paneled rear wall.
    pieces.extend([
        _box([LO,HEAD-.08,BACK],[HI,HEAD,.015],SOFFIT),
        _box([LO,FLOOR,BACK-.14],[HI,HEAD,BACK],WALL_BACKING),
        _box([LO,FLOOR,BACK],[LO+.08,HEAD,.0],PALE),
        _box([HI-.08,FLOOR,BACK],[HI,HEAD,.0],PALE),
        _box([LO,HEAD-.13,FRONT-.032],[HI,HEAD,FRONT+.016],PALE),
    ])
    supports.extend(pieces[-5:-1])
    for i,y in enumerate(np.arange(FLOOR+.30,HEAD-.26,.48)):
        for a,b in [(PIERS[0][1],6.82),(8.65,11.50),(13.26,HI)]:
            pieces.append(_box([a,y,BACK+.004],[b,y+.020,BACK+.011],STONE_LINE))
    for a,b,top,panes in [(11.50,13.24,109.13,2),(6.82,8.65,108.74,1)]:
        depth=BACK+.034
        pieces.append(_box([a,FLOOR,depth-.024],[b,top,depth],WOOD))
        for x in np.linspace(a+.037,b-.037,panes+1):
            pieces.append(_box([x-.028,FLOOR,depth],[x+.028,top+.033,depth+.06],STONE_LINE))
        if panes==2:
            half=(a+b)*.5
            for k in (a,half):
                for y in np.linspace(FLOOR+.18,top-.53,4):
                    pieces.append(_box([k+.14,y,depth+.006],[k+(b-a)*.5-.14,y+.34,depth+.028],BLACK))
        for end in np.linspace(a+.02,b-.02,10):
            q=(end-(a+b)*.5)/((b-a)*.51)
            arc=top+.12+.22*np.sqrt(max(0.,1-q*q))
            pieces.append(_box([end-.105,arc,BACK+.003],[end+.105,arc+.07,BACK+.045],PALE))
    plate=_box([LO,BOTTOM,BACK],[HI,FLOOR,.025],BRICK)
    return trimesh.util.concatenate(pieces),trimesh.util.concatenate(supports),plate


def _changed_layouts(payload,local,scope):
    fields=[(payload['LocalFacadePlacements'],True)]
    if 'FacadeBatches' in payload:
        fields.extend((item,False) for item in children_by_name(payload['FacadeBatches']).values())
    edits=[]
    removed=[]
    for item,embedded in fields:
        node=_value(item)
        data=json.loads(node.text)
        rows=data['modules'] if embedded else data
        keep=[]
        for row in rows:
            if row['wall']==FEATURE+'-0-2':
                x,y,_=trimesh.transform_points([row['xyz']],local)[0]
                if scope.covers(shapely.Point(x,y)):
                    removed.append(row['id'])
                    continue
            keep.append(row)
        if len(keep)!=len(rows):
            if embedded:
                data['modules']=keep
            edits.append((node,data if embedded else keep))
    return edits,removed


def replay_tan_portico(place,manifest):
    place=Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Tan Hall portico requires its original Berkeley coordinate frame')
    for name,digest in SOURCE_FILES.items():
        if checksum(HERE/name)!=digest:
            raise ValueError(f'Tan Hall photograph or scan differs: {name}')
    edge=json.loads((ROOT/'build/wall-observability/edges.json').read_bytes())['features'][EDGE]
    transform=_profile(edge)
    local=np.linalg.inv(transform)
    scope=shapely.box(LO,BOTTOM,HI,HEAD)
    details, collision, paving=_detail()
    source_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    metadata=json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata}:
        raise ValueError('Tan Hall native conversion differs from place')
    arrays=children_by_name(payload['Geometry'])
    baseline={r['node']:r for r in metadata['meshes'] if r['node'] in {WALL,COLLISION}}
    if baseline.keys()!={WALL,COLLISION} or any(r['node'].startswith(HOST+'_north_portico') for r in metadata['meshes']):
        raise ValueError('Tan Hall original north wall or collision host has already changed')
    old={node:_native_blob(arrays[row['key']]) for node,row in baseline.items()}
    edits,removed=_changed_layouts(payload,local,scope)
    if len(removed)!=14:
        raise ValueError(f'Tan Hall fixture layout changed ({len(removed)} lower north placements)')
    cut={node:_clip(row,old[node],local,scope) for node,row in baseline.items()}
    if cut[COLLISION][2]<scope.area-.01 or cut[WALL][2]<.66*scope.area:
        raise ValueError(f'Tan Hall north cut is incomplete ({cut[COLLISION][2]:.2f}, {cut[WALL][2]:.2f})')
    cooked={}
    groups={'surfaces':(details,False,False),'collision':(collision,True,True),'brick':(paving,True,False)}
    for name,(mesh,walk,proxy) in groups.items():
        node=HOST+'_north_portico_'+name
        _, _, geo, imgs, staged=preview_document(node,SCALE)
        attrs={} if proxy else {'vertex_colors':mesh.visual.vertex_colors}
        pack_node(transform,mesh,attrs,np.zeros(3),SCALE,geo,imgs,staged,node,None)
        row,=staged['meshes']
        blob=_native_blob(children_by_name(geo)[row['key']])
        row={**row,'key':node+'_1','walkable':walk}
        if proxy:
            row['collisionProxy']=True
        _verify_mesh(row,blob,metadata)
        cooked[name]=(row,blob)
    coords=lambda row,blob: from_triangles((geometry_columns(row,blob)[0]+row['center'])*SCALE)
    baseline_wall=coords(baseline[WALL],old[WALL])
    retained=coords(*cut[WALL][:2])
    new_parts=coords(*cooked['surfaces'])
    both=trimesh.util.concatenate([retained,new_parts])
    raw=np.load(HERE/'survey/evaluation_only_lidar.npy')
    x,d,y,c,f,n=raw.T
    allowed=((c==6)|((c==1)&(f==1)&(n==1)))&(d>-2.85)&(d<-2.28)&(y>106.78)&(y<HEAD)
    support_gate=np.zeros(len(x),bool)
    for a,b in PIERS:
        support_gate|=(x>=a)&(x<=b)
    points=trimesh.transform_points(raw[allowed&support_gate][:,[0,2,1]],transform)
    before,after=[float(trimesh.proximity.closest_point(model,points)[1].mean()) for model in (baseline_wall,both)]
    if len(points)<4 or after>=before*.45 or after>.25:
        raise ValueError(f'Tan Hall independent pier grade does not pass: {len(points)} {before:.3f} → {after:.3f}')
    checks=np.array([[s,y,1.2] for a,b in BAYS for s in np.linspace(a+.36,b-.36,6)
                     for y in (FLOOR+.60,FLOOR+1.8,FLOOR+2.65)])
    eye=trimesh.transform_points(checks,transform)
    dirs=np.broadcast_to(-transform[:3,2],eye.shape)
    visual_hits, _, _=both.ray.intersects_location(eye,dirs,multiple_hits=False)
    collider=trimesh.util.concatenate([coords(*cut[COLLISION][:2]),coords(*cooked['collision'])])
    solid_hits, _, _=collider.ray.intersects_location(eye,dirs,multiple_hits=False)
    for hits in (visual_hits,solid_hits):
        place_depth=trimesh.transform_points(hits,local)[:,2]
        if len(hits)!=len(checks) or (place_depth>BACK+.12).any():
            raise ValueError('Tan Hall recess is still obstructed before its rear wall')
    for item,layout in edits:
        item.text=json.dumps(layout,separators=(',',':'),allow_nan=False)
    old_count=metadata['triangles']
    for node,(row,blob,_) in cut.items():
        _verify_mesh(row,blob,metadata)
        arrays_raw=baseline[node]
        payload['Geometry'].remove(arrays[arrays_raw['key']])
        put_bytes(payload['Geometry'],row['key'],blob)
        metadata['triangles']+=row['faces']-arrays_raw['faces']
    metadata['meshes']=[cut[r['node']][0] if r['node'] in cut else r for r in metadata['meshes']]
    for row,blob in cooked.values():
        if row['key'] in arrays:
            raise ValueError('Tan Hall local portico mesh key is already occupied')
        put_bytes(payload['Geometry'],row['key'],blob)
        metadata['meshes'].append(row)
        metadata['triangles']+=row['faces']
    value.text=json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,metadata,conversion,prior)
    return {'feature':FEATURE,'input_place_sha256':source_sha,'place_sha256':digest,
            'net_triangles':metadata['triangles']-old_count,
            'mesh_triangles':{row['node']:row['faces'] for row,_ in cooked.values()},
            'pier_station_ranges_m':PIERS,'pier_depth_m':FRONT,'head_elevation_m':HEAD,
            'paving_elevation_m':FLOOR,'estimated_rear_depth_m':BACK,
            'clear_visual_paths':len(visual_hits),'clear_collision_paths':len(solid_hits),
            'older_independent_pier_count':len(points),'older_pier_mae_m':[before,after],
            'suppressed_generic_placements':removed,
            'sources':['https://odac.berkeley.edu/wayfinding/campus-buildings/tan-hall',
                       'https://chemistry.berkeley.edu/news/tan-kah-kee-hall'],
            'limits':'The piers and paving use airborne measurements. Soffit, rear plane, door dimensions and trim are photo estimates. The release models the exterior arcade through to closed doors.'}
