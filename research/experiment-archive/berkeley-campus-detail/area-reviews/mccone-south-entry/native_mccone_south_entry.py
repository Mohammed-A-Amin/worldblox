"""Replay McCone Hall's south doors and ground glazing under the surveyed canopy."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from native_tan_portico import _clip
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE=Path(__file__).resolve().parent
FEATURE='w24025437'
HOST='r00_c04_w24025437_0_0_0_building'
WALL=HOST+'-wall-finish'
COLLISION='Collision-'+HOST
SLAB='r00_c04_w24025437_south_canopy_slab'
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
LO,HI=8.906,21.802
BOTTOM,TOP=93.095,97.440
WALL_DEPTH=-1.275
LANDING=93.71
DOOR=(10.30,LANDING,14.11,96.46)
PICTURE=(16.71,93.97,20.68,96.43)
SOURCES={
    HERE/'south.jpg':'a412e2e0934f71170e02b98dd79f7339b0822ccc9fc9d4dee1cc20eb9c8195c5',
    HERE/'close.jpg':'40131b0981cadc7f0dd0ec70694773a80ab1b093c0bae50400454b22092ab6b0',
    HERE/'camera-fit.json':'95cac5b26ad59780ff2254efad01b637d6805c6cbdb6631dbbb9885e012fbf16',
    HERE.parent/'53/review.json':'55695d3b91d222d0b07862a7655c641bd229161b68d87fc265c9d8e1b7683358',
    HERE.parent/'53/CA_AlamedaCo_3_2021.npz':'6634997954af9965c9920e6bbb4d56ea127f4fafb05aa43ca41451d12b3854bf',
    HERE.parent/'53/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npz':'8b5a0b1d30c36ea8160a6f5f60b6aaa97b9cc2c132056ab792ab05574ef29b3e',
}
REMOVED_LAYOUTS={'facade-w24025437-0-3-1-0',*(f'trim-w24025437-0-3-base-2-{i}' for i in range(3))}
CONCRETE=(177,165,142,255)
METAL=(54,54,48,255)
GLASS_UPPER=(62,76,80,255)
GLASS_LOWER=(51,59,60,255)
STONE=(145,140,124,255)


def _box(low,high,color):
    m=trimesh.creation.box(np.subtract(high,low))
    m.apply_translation((np.asarray(low)+high)*.5)
    m.visual.vertex_colors=np.tile(color,(len(m.vertices),1))
    return m


def _scene():
    panels=[]
    for a,b in ((LO,DOOR[0]),(DOOR[2],PICTURE[0]),(PICTURE[2],HI)):
        panels.append(_box([a,BOTTOM,WALL_DEPTH-.14],[b,TOP,WALL_DEPTH],CONCRETE))
    for a,y0,b,y1 in (DOOR,PICTURE):
        panels.extend([
            _box([a,BOTTOM,WALL_DEPTH-.14],[b,y0,WALL_DEPTH],CONCRETE),
            _box([a,y1,WALL_DEPTH-.14],[b,TOP,WALL_DEPTH],CONCRETE),
        ])
    panels.extend([
        _box([LO,BOTTOM,WALL_DEPTH],[LO+.075,TOP,.017],CONCRETE),
        _box([HI-.075,BOTTOM,WALL_DEPTH],[HI,TOP,.017],CONCRETE),
        _box([LO,97.430,WALL_DEPTH-.045],[HI,97.665,-.105],CONCRETE),
    ])
    supports=panels.copy()
    for xy,door in [(DOOR,True),(PICTURE,False)]:
        a,y0,b,y1=xy
        d=WALL_DEPTH-.12
        body=d-.06
        styles=[a,(a+b)*.5-.90,(a+b)*.5,(a+b)*.5+.90,b] if door else np.linspace(a,b,4)
        cross=y1-.62 if door else y0+.81
        panels.extend([
            _box([a,y0,body],[b,cross,d],GLASS_LOWER),
            _box([a,cross,body],[b,y1,d],GLASS_UPPER),
        ])
        for x in styles:
            panels.append(_box([x-.037,y0,d],[x+.037,y1+.025,d+.048],METAL))
        for h in (y0,cross,y1):
            panels.append(_box([a,h-.030,d],[b,h+.030,d+.048],METAL))
        panels.extend([
            _box([a-.105,y0-.07,d],[a, y1+.065,WALL_DEPTH+.011],STONE),
            _box([b,y0-.07,d],[b+.105,y1+.065,WALL_DEPTH+.011],STONE),
            _box([a,y1,d],[b,y1+.10,WALL_DEPTH+.011],STONE),
            _box([a,y0-.09,d],[b,y0,WALL_DEPTH+.011],STONE),
        ])
        supports.append(_box([a,y0,body],[b,y1,d],METAL))
        if door:
            center=(a+b)*.5
            for x in (center-.20,center+.20):
                panels.append(_box([x-.018,94.57,d+.059],[x+.018,94.91,d+.114],STONE))
    landing=_box([DOOR[0]-.07,LANDING-.21,WALL_DEPTH-.02],[DOOR[2]+.10,LANDING,1.075],STONE)
    return trimesh.util.concatenate(panels),trimesh.util.concatenate(supports),landing


def _layouts(payload):
    fields=[(payload['LocalFacadePlacements'],True)]
    if 'FacadeBatches' in payload:
        fields.extend((item,False) for item in children_by_name(payload['FacadeBatches']).values())
    edits=[]
    observed=set()
    for item,embedded in fields:
        value=_value(item)
        raw=json.loads(value.text)
        rows=raw['modules'] if embedded else raw
        removed=[row for row in rows if row['id'] in REMOVED_LAYOUTS]
        if not removed:
            continue
        if any(row['wall']!=FEATURE+'-0-3' for row in removed):
            raise ValueError('A McCone lower layout now belongs to a different facade')
        observed.update(row['id'] for row in removed)
        keep=[row for row in rows if row['id'] not in REMOVED_LAYOUTS]
        if embedded:
            raw['modules']=keep
        edits.append((value,raw if embedded else keep))
    if observed!=REMOVED_LAYOUTS:
        raise ValueError('McCone expected stock fixtures changed')
    return edits


def _profile():
    frame=json.loads((HERE.parent/'53/review.json').read_bytes())['frame']
    start,axis,out=(np.asarray(frame[k]) for k in ('station_zero_east_south_m','axis_east_south','outward_east_south'))
    transform=np.eye(4)
    transform[:3,0]=[axis[0],0,axis[1]]
    transform[:3,2]=[out[0],0,out[1]]
    transform[:3,3]=[start[0],0,start[1]]-ORIGIN
    return transform


def replay_mccone_south_entry(place,manifest):
    place=Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('McCone south entrance requires its original Berkeley coordinate frame')
    for path,digest in SOURCES.items():
        if checksum(path)!=digest:
            raise ValueError(f'McCone south source changed: {path}')
    transform=_profile()
    local=np.linalg.inv(transform)
    scope=shapely.box(LO,BOTTOM,HI,TOP)
    surfaces,colliders,landing=_scene()
    source_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    meta=json.loads(value.text)
    if meta['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('McCone native conversion differs from place')
    arrays=children_by_name(payload['Geometry'])
    old={r['node']:r for r in meta['meshes'] if r['node'] in {WALL,COLLISION,SLAB}}
    if old.keys()!={WALL,COLLISION,SLAB} or any(r['node'].startswith(HOST+'_south_entry') for r in meta['meshes']):
        raise ValueError('McCone requires the current untouched south wall and measured canopy')
    raw={key:_native_blob(arrays[r['key']]) for key,r in old.items()}
    coordinates=lambda r,blob: (geometry_columns(r,blob)[0]+r['center'])*SCALE
    slab=trimesh.transform_points(coordinates(old[SLAB],raw[SLAB]).reshape(-1,3),local)
    if abs(slab.min(axis=0)[2]-(-.120))>.005 or abs(slab.min(axis=0)[1]-97.44)>.005:
        raise ValueError('McCone canopy no longer meets the new south soffit')
    replace={node:_clip(old[node],raw[node],local,scope) for node in (WALL,COLLISION)}
    if replace[COLLISION][2]<scope.area*.995 or replace[WALL][2]<scope.area*.70:
        raise ValueError(f'McCone south wall cut is incomplete: {replace[WALL][2]}, {replace[COLLISION][2]}')
    edits=_layouts(payload)

    updated={}
    for role,mesh,walk,proxy in [('detail',surfaces,False,False),('collision',colliders,True,True),
                                ('landing',landing,True,False)]:
        name=HOST+'_south_entry_'+role
        _, _, geo, imgs, stage=preview_document(name,SCALE)
        attrs={} if proxy else {'vertex_colors':mesh.visual.vertex_colors}
        pack_node(transform,mesh,attrs,np.zeros(3),SCALE,geo,imgs,stage,name,None)
        staged,=stage['meshes']
        blob=_native_blob(children_by_name(geo)[staged['key']])
        row={**staged,'key':name+'_1','walkable':walk}
        if proxy:
            row['collisionProxy']=True
        _verify_mesh(row,blob,meta)
        if row['key'] in arrays:
            raise ValueError('McCone south entrance key already present')
        updated[role]=(row,blob)

    def packed_mesh(row,blob):
        return from_triangles(coordinates(row,blob))
    def merged(node,role):
        return trimesh.util.concatenate([packed_mesh(*replace[node][:2]),packed_mesh(*updated[role])])
    apertures=[(s,y,1.6) for a,l,b,h in (DOOR,PICTURE) for s in np.linspace(a+.20,b-.20,13)
               for y in np.linspace(l+.23,h-.17,3)]
    eyes=trimesh.transform_points(np.asarray(apertures),transform)
    directions=np.broadcast_to(-transform[:3,2],eyes.shape)
    for candidate in (merged(WALL,'detail'),merged(COLLISION,'collision')):
        hits, _, _=candidate.ray.intersects_location(eyes,directions,multiple_hits=False)
        depths=trimesh.transform_points(hits,local)[:,2]
        if len(hits)!=len(eyes) or (depths>WALL_DEPTH+.012).any():
            raise ValueError('McCone door or picture window is still blocked before the inset')
    scans=[]
    for path in (HERE.parent/'53/CA_AlamedaCo_3_2021.npz',HERE.parent/'53/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npz'):
        query=np.load(path)['points']
        s,d,y,c=query[:,:4].T
        mask=(s>=DOOR[0])&(s<=DOOR[2])&(d>=.15)&(d<=1.05)&(y>93.50)&(y<93.95)&np.isin(c,[1,2,6])
        points=trimesh.transform_points(query[mask][:,[0,2,1]],transform)
        if len(points):
            residual=trimesh.proximity.closest_point(packed_mesh(*updated['landing']),points)[1]
            scans.append({'dataset':path.stem,'landing_returns':len(points),'landing_mae_m':float(np.mean(residual))})
    if not scans or scans[0]['landing_returns']<125 or scans[0]['landing_mae_m']>.075:
        raise ValueError('McCone photographed landing does not agree with the packed geometry and survey')
    for node,(row,blob,_) in replace.items():
        _verify_mesh(row,blob,meta)
        payload['Geometry'].remove(arrays[old[node]['key']])
        put_bytes(payload['Geometry'],row['key'],blob)
    initial=meta['triangles']
    for node,(row,_,_) in replace.items():
        meta['triangles']+=row['faces']-old[node]['faces']
    meta['meshes']=[replace[r['node']][0] if r['node'] in replace else r for r in meta['meshes']]
    for row,blob in updated.values():
        put_bytes(payload['Geometry'],row['key'],blob)
        meta['meshes'].append(row)
        meta['triangles']+=row['faces']
    for node,layout in edits:
        node.text=json.dumps(layout,separators=(',',':'),allow_nan=False)
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    return {'feature':FEATURE,'input_place_sha256':source_sha,'place_sha256':digest,
            'net_triangles':meta['triangles']-initial,
            'mesh_triangles':{r['node']:r['faces'] for r,_ in updated.values()},
            'door_s_y_bounds_m':DOOR,'picture_s_y_bounds_m':PICTURE,'ground_wall_depth_m':WALL_DEPTH,
            'landing':scans,'packed_visual_probes':len(eyes),'packed_collision_probes':len(eyes),
            'suppressed_generic_placements':sorted(REMOVED_LAYOUTS),'preserved_canopy_node':SLAB,
            'source_pages':['https://odac.berkeley.edu/wayfinding/campus-buildings/mccone-hall',
                            'https://geography.berkeley.edu/sites/default/files/mccone_bep_2023.pdf#page=18'],
            'limits':'Canopy and landing are survey-positioned. Photo control places the two openings. Exact panel widths, tint and trim are approximate. External lower steps and ramp are outside the rebuilt portion.'}
