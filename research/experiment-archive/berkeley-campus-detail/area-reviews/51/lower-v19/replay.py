"""Apply only the archived lower Zellerbach east entry to exact V19."""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from native_tan_portico import _clip
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent
ROOT=ARCHIVE.parents[1]
FEATURE='w24025430'
HOST='r04_c03_'+FEATURE+'_0_0_0_building'
WALL=HOST+'-wall-finish'
PROXY='Collision-'+HOST
SCALE=.28
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
LOWER=('shadow_concrete','entry_pier','entry_glass','entry_landing','metal')
UNCHANGED_COLLISION='d0ec88a4b12976d524d05cdeee8af9c0338ad646fd6304619c6e55606eb9a9e6'
OLD_BASES={f'trim-{FEATURE}-0-0-base-0-{i}' for i in range(13)}


def transform(review):
    view=review['extent_m']
    start,along,out=(np.asarray(view[k]) for k in ('start_east_south','axis_south_to_north_east_south','outward_east_south'))
    m=np.eye(4)
    m[:3,0]=[along[0],0,along[1]]
    m[:3,2]=[out[0],0,out[1]]
    m[:3,3]=[start[0],0,start[1]]-ORIGIN
    return m


def coordinates(row,data):
    return (geometry_columns(row,data)[0]+row['center'])*SCALE


def local_mesh(row,data,inv):
    c=coordinates(row,data)
    return from_triangles(trimesh.transform_points(c.reshape(-1,3),inv).reshape(-1,3,3))


def archive_part(review,role):
    row=dict(review['native'][role])
    path=ARCHIVE/row.pop('path')
    expected=row.pop('sha256')
    data=path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError(f'Zellerbach entrance archive changed: {role}')
    row.pop('max_xyz_delta_m')
    return row,data


def layout_edits(payload):
    fields=[(payload['LocalFacadePlacements'],True)]
    fields.extend((obj,False) for obj in children_by_name(payload.get('FacadeBatches',ET.Element('Item'))).values())
    changed=[]
    found=set()
    for obj,embedded in fields:
        value=_value(obj)
        data=json.loads(value.text)
        rows=data['modules'] if embedded else data
        remove=[row for row in rows if row['id'] in OLD_BASES]
        if not remove:
            continue
        if any(row['wall']!=FEATURE+'-0-0' for row in remove):
            raise ValueError('Zellerbach lower facade wall identification differs')
        found.update(row['id'] for row in remove)
        keep=[row for row in rows if row['id'] not in OLD_BASES]
        if embedded:
            data['modules']=keep
        changed.append((value,data if embedded else keep))
    if found!=OLD_BASES:
        raise ValueError('Original lower east facade kit placements changed')
    return changed


def plaza_check(meta,arrays,inv,landing):
    visible=[]
    for row in meta['meshes']:
        name=row['node']
        if not name.startswith(('r04_c03_','r04_c04_')) or not (
                name.endswith('_ground') or any(x in name for x in ('_pavers_','_concrete_','_brick_'))):
            continue
        mesh=local_mesh(row,_native_blob(arrays[row['key']]),inv)
        faces=mesh.triangles
        keep=(faces.min(axis=1)<[41,80.40,1.1]).all(axis=1)&(faces.max(axis=1)>[10,79.4,-1]).all(axis=1)
        if keep.any():
            visible.append(faces[keep])
    ground=from_triangles(np.concatenate(visible))
    src=np.array([[x,82,.751] for x in (13,20,27,34,38)],float)
    down=np.broadcast_to([0,-1,0],src.shape)
    g,idx,_=ground.ray.intersects_location(src,down,multiple_hits=False)
    if len(idx)!=len(src):
        raise ValueError('Zellerbach current plaza grade could not be sampled')
    src[:,2]=.60
    first,i,_=landing.ray.intersects_location(src,down,multiple_hits=False)
    if len(i)!=len(src):
        raise ValueError('Zellerbach landing has missing sampled tread geometry')
    rises=np.abs(first[np.argsort(i),1]-g[np.argsort(idx),1])
    if (rises>.19).any() or (rises<.03).any():
        raise ValueError(f'Zellerbach lower apron does not align to current plaza: {rises}')
    return rises.tolist()


def replay(place,manifest):
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Zellerbach requires the original assembly frame')
    review=json.loads((ARCHIVE/'review.json').read_bytes())
    if checksum(ARCHIVE/'commons-east.jpg')!='38768575e90ea443af986f564a347e0802dff7a0d10042248fe3bd51994a6c44':
        raise ValueError('Zellerbach archival ground photo changed')
    place=Path(place)
    original=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    pkg=ET.parse(place)
    storage=children_by_name(pkg.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    meta=json.loads(value.text)
    if meta['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Zellerbach original Studio conversion differs')
    cast=[row['node'] for row in meta['meshes'] if row['node'].startswith('r04_c03_zellerbach_upper_')]
    if len(cast)!=4:
        raise ValueError('Zellerbach approved upper portion is missing')
    arrays=children_by_name(payload['Geometry'])
    previous={row['node']:row for row in meta['meshes'] if row['node'] in (WALL,PROXY)}
    old={key:_native_blob(arrays[row['key']]) for key,row in previous.items()}
    if sha256(old[PROXY]).hexdigest()!=UNCHANGED_COLLISION:
        raise ValueError('Zellerbach archived lower collision input differs')
    inverse=np.linalg.inv(transform(review))
    lower=shapely.box(.64,80.219,review['extent_m']['length']-.62,83.248)
    row,raw,area=_clip(previous[WALL],old[WALL],inverse,lower)
    if area<lower.area*.90:
        raise ValueError(f'Zellerbach current lower wall cut is incomplete: {area:.3f}')
    collision,data=archive_part(review,'collision_proxy')
    collision={**collision,'node':PROXY,'key':previous[PROXY]['key'],'chunk':1,'tile':None}
    mods={WALL:(row,raw),PROXY:(collision,data)}
    additions={}
    for role in LOWER:
        r,b=archive_part(review,role)
        if role=='metal':
            corners=coordinates(r,b)
            upper=(corners[:,:,1].max(axis=1)+ORIGIN[1])>=83.24
            columns=geometry_columns(r,b)
            b,counts=pack_corners([(c[~upper], '<f4' if i<3 else 'u1') for i,c in enumerate(columns)])
            r={**r,'counts':counts,'faces':int(np.count_nonzero(~upper)),
               'node':HOST+'_lower_entry_metal'}
            if r['faces']!=384:
                raise ValueError('Zellerbach archive lower metal count changed')
        elif role=='entry_pier':
            r={**r,'collisionProxy':True}
        r={**r,'key':r['node']+'_1','chunk':1,'tile':None}
        if r['key'] in arrays:
            raise ValueError('Zellerbach lower entrance already exists')
        additions[role]=(r,b)
    for r,b in [*mods.values(),*additions.values()]:
        _verify_mesh(r,b,meta)
    edits=layout_edits(payload)
    steps=plaza_check(meta,arrays,inverse,local_mesh(*additions['entry_landing'],inverse))
    lower_shell=local_mesh(*mods[WALL],inverse)
    front=trimesh.util.concatenate([lower_shell,*[local_mesh(*addition,inverse) for addition in additions.values()]])
    phys=trimesh.util.concatenate([local_mesh(*mods[PROXY],inverse),local_mesh(*additions['entry_pier'],inverse)])
    eyes=np.array([[x,y,2] for x in review['packed_frontal_probes']['entry_stations_m'] for y in (80.55,81.42,82.75)])
    sights=np.broadcast_to([0,0,-1],eyes.shape)
    for shell in (front,phys):
        hits,ids,_=shell.ray.intersects_location(eyes,sights,multiple_hits=False)
        if len(ids)!=len(eyes) or (hits[:,2]>-.99).any():
            raise ValueError('Current Zellerbach front face obstructs the proposed recessed doorway')
    for node,(r,b) in mods.items():
        payload['Geometry'].remove(arrays[previous[node]['key']])
        put_bytes(payload['Geometry'],r['key'],b)
    for r,b in additions.values():
        put_bytes(payload['Geometry'],r['key'],b)
    for item,layout in edits:
        item.text=json.dumps(layout,separators=(',',':'),allow_nan=False)
    initial=meta['triangles']
    meta['meshes']=[mods[r['node']][0] if r['node'] in mods else r for r in meta['meshes']]+[r for r,_ in additions.values()]
    meta['triangles']=sum(r['faces'] for r in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,pkg,meta,conversion,prior)
    return {'input_place_sha256':original,'place_sha256':digest,'mesh_nodes':[WALL,PROXY,*[r['node'] for r,_ in additions.values()]],
            'suppressed_placements':sorted(OLD_BASES),'net_triangles':meta['triangles']-initial,'exterior_cut_m2':area,
            'main_door_depth_m':-1.39,'visual_entry_rays':len(eyes),'collision_entry_rays':len(eyes),
            'observed_existing_plaza_to_first_riser_m':steps,'preserved_upper_nodes':cast,
            'sources':['https://odac.berkeley.edu/wayfinding/campus-buildings/zellerbach-hall',
                       'https://commons.wikimedia.org/wiki/File:Berkeley_Zellerbach_Hall.jpg',
                       'https://files.eric.ed.gov/fulltext/ED125078.pdf#page=37'],
            'limits':'The north/south ramp and all native terrain are outside this replay. Door-bank dimensions and short rises are archived photo estimates checked against the current plaza.'}


if __name__=='__main__':
    base=ROOT/'ground-photo-campus-v19-verified'
    source=once(base)
    stage=HERE/'native-preview'
    stage.mkdir(exist_ok=True)
    place=stage/source.name
    shutil.copy2(source,place)
    shutil.copy2(source.with_name('conversion.json'),place.with_name('conversion.json'))
    receipt=replay(place,json.loads((base/'Rebuilt/geometry/manifest.json').read_bytes()))
    (stage/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    pat=lambda items:'^(?:'+'|'.join(map(re.escape,items))+')$'
    spec={'baseline':str(source),'patch':str(place),'patch_sha256':receipt['place_sha256'],
          'key':'zellerbach-lower-east-entrance','nodes':pat(receipt['mesh_nodes']),
          'placements':pat(receipt['suppressed_placements'])}
    (stage/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
