"""Replace the V21 Dwinelle public east entry's procedural apertures."""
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
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'ground-photo-campus-v21-verified'
SCALE = .28
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
HOST = 'r03_c03_r18934_0_0_0_building'
WALL = HOST + '-wall-finish'
DETAIL = HOST + '_east_photo_entry'
COLLISION = 'Collision-' + HOST
SCOPE = shapely.box(11.02, 85.015, 30.73, 90.52)
PANEL, GLASS, METAL = (185,178,158,255), (47,54,51,255), (112,118,111,255)
TRANSOM = (37,43,42,255)
SASHES = {f'facade-r18934-0-5-{row}-{level}' for row in range(3,9) for level in (2,3)}


def matrix():
    f = json.loads((HERE/'frame.json').read_bytes())
    x,u,v = (np.asarray(f[k]) for k in ('start','along','outward'))
    m = np.eye(4)
    m[:3,0] = [u[0],0,u[1]]
    m[:3,2] = [v[0],0,v[1]]
    m[:3,3] = np.array([x[0],0,x[1]]) - ORIGIN
    return m


def rectangles():
    photo = HERE.parent/'34/dwinelle-odac.jpg'
    if checksum(photo)!='8bc268bc2106991247b5313fde372ca8e80fcb969575fe0babf7fafe3e05bb68':
        raise ValueError('Pinned UC Berkeley ground photo changed')
    marks = json.loads((photo.parent/'review.json').read_bytes())['sources']['dwinelle']['landmarks_px']
    f = json.loads((HERE/'frame.json').read_bytes())
    center = float((np.array(f['plaza_stair_top'])-f['start'])@np.array(f['along']))
    station = (1892.,center)
    # Horizontal control is the unobscured north corner at x~3680.
    # Vertical control combines the observed exposed landing and surveyed roof leading edge.
    x_scale = center/(3680.-1892.)
    y_scale = (98.79-85.10)/(2094.-930.)
    shapes = {}
    for name, quad in marks.items():
        if not (name.endswith('portal') or name in {'left window','right window'}):
            continue
        x,y = np.asarray(quad).T
        s = station[1] + (station[0]-x)*x_scale
        z = 85.10+(2094.-y)*y_scale
        shapes[name] = (float(s.min()), float(z.min()), float(s.max()), float(z.max()))
    return shapes


def profile_depth(s):
    return -.0899 - .00192*(s-20.35368)


def box(a,b,h0,h1,d0,d1,color):
    s = (a+b)/2
    mesh=trimesh.creation.box([b-a,h1-h0,d1-d0])
    mesh.apply_translation([s,(h0+h1)/2,(d0+d1)/2+profile_depth(s)])
    mesh.visual.vertex_colors=np.tile(color,(len(mesh.vertices),1))
    return mesh


def front_panel(apertures):
    surround = SCOPE.difference(shapely.union_all([shapely.box(*r) for r in apertures.values()]))
    faces=[]
    for xy in shapely.constrained_delaunay_triangles(surround).geoms:
        uv=np.asarray(xy.exterior.coords)[:3]
        if not xy.exterior.is_ccw:
            uv=uv[::-1]
        faces.append(np.c_[uv,profile_depth(uv[:,0])+.003])
    solid=from_triangles(np.asarray(faces))
    solid.visual.vertex_colors=np.tile(PANEL,(len(solid.vertices),1))
    pieces=[solid]
    for name,(a,b,c,d) in apertures.items():
        door=name.endswith('portal')
        dback=-.24 if door else -.13
        split=b+2.40 if door else b+1.13
        for z0,z1,color in ((b,split,GLASS),(split,d,TRANSOM if door else GLASS)):
            pieces.append(box(a,c,z0,z1,dback-.04,dback,color))
        pieces.extend([box(a,a+.085,b,d,dback,.004,PANEL),box(c-.085,c,b,d,dback,.004,PANEL),
                       box(a,c,d-.068,d,dback,.004,PANEL),
                       box(a,c,b,b+.068,dback,.004,PANEL)])
        for s in (a+.075,(a+c)/2,c-.075):
            pieces.append(box(s-.036,s+.036,b+.05,split+(0 if door else (d-split)),dback,dback+.052,METAL))
        bars=(b+.58,split,d-.42) if door else (split,)
        for z in bars:
            pieces.append(box(a+.055,c-.055,z-.033,z+.033,dback,dback+.055,METAL))
        if door:
            for s in ((a+c)/2-.16,(a+c)/2+.16):
                pieces.append(box(s-.012,s+.012,b+.97,b+1.23,dback+.055,dback+.11,METAL))
    return trimesh.util.concatenate(pieces)


def reject_generic(payload):
    values=[(_value(payload['LocalFacadePlacements']),True)]
    values.extend((_value(item),False) for item in children_by_name(payload['FacadeBatches']).values())
    found=set()
    for item,is_root in values:
        content=json.loads(item.text)
        before=content['modules'] if is_root else content
        after=[]
        for row in before:
            ident=row['id']
            if ident not in SASHES:
                after.append(row)
            elif row['wall']!='r18934-0-5' or row['kit']!='Inset-ConcreteFin' or ident in found:
                raise ValueError('Unexpected Dwinelle stock aperture scope')
            else:
                found.add(ident)
        if before!=after:
            if is_root:
                content['modules']=after
            item.text=json.dumps(content if is_root else after,separators=(',',':'),allow_nan=False)
    if found!=SASHES:
        raise ValueError(f'Missing original Dwinelle stock apertures: {SASHES-found}')


def metric(row,blob,m):
    vertices=(geometry_columns(row,blob)[0]+row['center'])*SCALE
    return from_triangles(trimesh.transform_points(vertices.reshape(-1,3),m).reshape(-1,3,3))


def gate(scene,apertures):
    samples=np.array([[x,y,1.70] for (a,b,c,d) in apertures.values()
                      for x in np.linspace(a+.18,c-.18,13) for y in np.linspace(b+.22,d-.16,13)])
    hit,ids,_=scene.ray.intersects_location(samples,np.tile([0,0,-1.],(len(samples),1)),multiple_hits=False)
    if len(ids)!=len(samples) or np.any(hit[:,2]>profile_depth(hit[:,0])-.04) or np.any(hit[:,2]<-.37):
        raise ValueError('The native photographed apertures do not expose the reconstructed reveals')
    return len(ids)


def replay(place):
    m=matrix()
    inverse=np.linalg.inv(m)
    features=rectangles()
    scene=front_panel(features)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    pkg=ET.parse(place)
    storage=children_by_name(pkg.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    meta=json.loads(value.text)
    if meta['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Current Dwinelle Studio payload differs')
    rows={row['node']:row for row in meta['meshes']}
    if not any(x.startswith('r03_c04_dwinelle_east_plaza_') for x in rows):
        raise ValueError('Replay requires the verified independent Dwinelle plaza geometry')
    arrays=children_by_name(payload['Geometry'])
    wall=rows[WALL]
    wallblob=_native_blob(arrays[wall['key']])
    edited,raw,area=_clip(wall,wallblob,inverse,SCOPE)
    if not SCOPE.area*.54<area<SCOPE.area*.85:
        raise ValueError(f'Dwinelle native cut deviates from expected footprint: {area:.3f}')
    _,_,geo,img,stage=preview_document(DETAIL,SCALE)
    pack_node(m,scene,{'vertex_colors':scene.visual.vertex_colors},np.zeros(3),SCALE,geo,img,stage,DETAIL,None)
    detail,=stage['meshes']
    blob=_native_blob(children_by_name(geo)[detail['key']])
    detail={**detail,'key':DETAIL+'_1','walkable':False}
    for r,b in ((edited,raw),(detail,blob)):
        _verify_mesh(r,b,meta)
    packed=trimesh.util.concatenate([metric(edited,raw,inverse),metric(detail,blob,inverse)])
    probes=gate(packed,features)
    reject_generic(payload)
    payload['Geometry'].remove(arrays[wall['key']])
    put_bytes(payload['Geometry'],wall['key'],raw)
    put_bytes(payload['Geometry'],detail['key'],blob)
    meta['meshes']=[edited if r['node']==WALL else r for r in meta['meshes']]+[detail]
    delta=edited['faces']+detail['faces']-wall['faces']
    meta['triangles']+=delta
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,pkg,meta,conversion,prior)
    return {'place_sha256':digest,'nodes':[WALL,DETAIL],'suppressed':sorted(SASHES),'net_triangles':delta,
            'reveal_ray_count':probes,'source_photo':'https://odac.berkeley.edu/sites/default/files/dwinelle_building.jpg',
            'rectangles_station_elevation_m':features,'existing_collision_preserved':COLLISION,
            'limits':'Door threshold is transferred from visible landing under the minor perspective assumption. Reveal depths and member gauges are approximated. Near-wall grade, balcony and existing collision remain outside this refinement.'}


if __name__=='__main__':
    base=once(BASE)
    output=HERE/'native-front-v21'
    output.mkdir(exist_ok=True)
    place=output/base.name
    shutil.copy2(base,place)
    shutil.copy2(base.with_name('conversion.json'),place.with_name('conversion.json'))
    proof=replay(place)
    (output/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    pattern=lambda xs:'^(?:'+'|'.join(map(re.escape,xs))+')$'
    spec={'baseline':str(base),'patch':str(place),'patch_sha256':proof['place_sha256'],
          'nodes':pattern(proof['nodes']),'placements':pattern(proof['suppressed']),
          'key':'dwinelle-east-photo-entrance'}
    (output/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(proof,indent=2))
