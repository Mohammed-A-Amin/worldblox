"""Replace the placeholder for the Morrison–Hertz covered timber walkway."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FEATURE='w312354278'
HOST='r03_c06_w312354278_0_0_0_building'
OLD={HOST,HOST+'-roof-finish',HOST+'-wall-finish','Collision-'+HOST}
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
PHOTO_HASHES={
    'southeast.jpg':'0adfced095ca3da486c30838ccc4808224255ffa57281b23adf0ecca242f0a21',
    'door.jpg':'4c49651f4d97d0864908bab45b714f3a1a952391aa5735f80d9c3c06b3385d41',
    'northeast.jpg':'3370d8e823ee5d8e9f812e6567d88c3de1f61a6f7f319ddcf8ec3a54c15f2e43',
    'map-frame.json':'129355d1b850071d978374b0e17286787705d70e1e062c9f9f0cfcfb67f1c874',
}
ROOF_HASHES={
    'primary':'f4b4b2ba18817efca8d03d3edc18a4f30cefc6df89e2a31c363c742078246526',
    'reference':'93831155c2949967fcf7ce8ba948fb21b0aec5385d738e9f835961bbd3b53e12',
}
POST_STATIONS=(.55,4.85,9.20,13.55,17.90)
POST_CROSS=(-3.24,3.48)
WOOD=(159,134,102,255)
ENDWOOD=(131,107,82,255)
SOFFIT=(179,156,121,255)
SLAB=(152,145,130,255)
CLAY=(102,72,56,255)


def _frame():
    data=json.loads((HERE/'map-frame.json').read_bytes())
    start,along,right=(np.asarray(data[k]) for k in ('start','along','right'))
    x=np.eye(4)
    x[:3,0]=[along[0],0,along[1]]
    x[:3,2]=[right[0],0,right[1]]
    x[:3,3]=[start[0],0,start[1]]-ORIGIN
    return x,shapely.Polygon(data['roof_ring'])


def _survey(transform):
    inverse=np.linalg.inv(transform)
    values=[]
    for label,digest in ROOF_HASHES.items():
        name=ROOT/'.cache/return-roofs-campus'/f'{FEATURE}-{label}.npy'
        if checksum(name)!=digest:
            raise ValueError(f'Walkway roof survey changed: {name}')
        world=np.load(name)[:,[0,2,1]]-ORIGIN
        values.append(trimesh.transform_points(world,inverse))
    return tuple(values)


def _y(model,s,c):
    ridge,north,south,base,tilt=model
    return base+(s-9.)*tilt-np.maximum((ridge-c)*north,(c-ridge)*south)


def _fit(a):
    s,h,c=a.T
    return least_squares(lambda m:_y(m,s,c)-h,[.10,.24,.24,103.,0],
                         loss='soft_l1',f_scale=.035).x


def _colored(m,c):
    m.visual.vertex_colors=np.tile(c,(len(m.vertices),1))
    return m


def _box(a,b,c):
    mesh=trimesh.creation.box(np.subtract(b,a))
    mesh.apply_translation((np.asarray(a)+b)*.5)
    return _colored(mesh,c)


def _beam(a,b,c,w=.22,d=.23):
    a,b=np.asarray(a),np.asarray(b)
    delta=b-a
    pose=trimesh.geometry.align_vectors([0,0,1],delta/np.linalg.norm(delta))
    pose[:3,3]=(a+b)*.5
    return _colored(trimesh.creation.box([w,d,np.linalg.norm(delta)],transform=pose),c)


def _roof(model,footprint):
    roof=[]
    ridge=model[0]
    for i,bands in enumerate([np.linspace(-4.3,ridge,12),np.linspace(ridge,4.7,12)]):
        for j,(lo,hi) in enumerate(zip(bands,bands[1:])):
            strip=footprint.intersection(shapely.box(-1,lo,21,hi))
            for k,polygon in enumerate(shapely.constrained_delaunay_triangles(strip).geoms):
                p=np.asarray(polygon.exterior.coords)[:3]
                m=from_triangles(np.column_stack([p[:,0],_y(model,*p.T),p[:,1]])[None])
                if m.face_normals[0,1]<0:
                    m.invert()
                shade=((i*5+j*7+k*3)%11)-5
                roof.append(_colored(m,tuple(x+shade for x in CLAY[:3])+(255,)))
                roof.append(_colored(m.copy().apply_translation([0,-.13,0]).invert(),SOFFIT))
    ring=np.asarray(footprint.exterior.coords)
    for a,b in zip(ring,ring[1:]):
        x=np.array([a,b,b,a])
        ys=_y(model,*x.T)-[0,0,.16,.16]
        p=np.column_stack([x[:,0],ys,x[:,1]])
        roof.append(_colored(from_triangles(p[[[0,1,2],[0,2,3]]]),ENDWOOD))
    return trimesh.util.concatenate(roof)


def _ground(meta,arrays,transform):
    inverse=np.linalg.inv(transform)
    triangles=[]
    for row in meta['meshes']:
        name=row['node']
        if not name.startswith(('r03_c05_','r03_c06_','r03_c07_','r02_c06_','r04_c06_')):
            continue
        if not (name.endswith('_ground') or any(x in name for x in ('_pavers_','_brick_','_concrete_'))):
            continue
        points=(geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
        local=trimesh.transform_points(points.reshape(-1,3),inverse).reshape(-1,3,3)
        keep=(local.min(axis=1)<[19.5,100.05,4.8]).all(axis=1) & (local.max(axis=1)>[-.5,96.0,-4.5]).all(axis=1)
        if keep.any():
            triangles.append(local[keep])
    return from_triangles(np.concatenate(triangles))


def _supports(model,ground):
    probes=np.array([[s,100.2,c] for s in POST_STATIONS for c in POST_CROSS])
    hits,ids,_=ground.ray.intersects_location(probes,np.broadcast_to([0,-1,0],probes.shape),multiple_hits=False)
    floors=np.full(len(probes),np.nan)
    floors[ids]=hits[:,1]
    if not np.isfinite(floors).all() or floats_outside(floors,97.8,99.2):
        raise ValueError('Walkway posts cannot connect to the current plaza floor')
    trim=[]
    posts=[]
    for (s,_,c),floor in zip(probes,floors):
        top=_y(model,s,c)-.20
        pair=[_box([s-.176,floor-.03,c-.176],[s+.176,top,c+.176],WOOD),
              _box([s-.210,floor-.025,c-.210],[s+.210,floor+.12,c+.210],SLAB)]
        trim.extend(pair)
        posts.append(trimesh.util.concatenate(pair))
    beam_start=len(trim)
    for c in POST_CROSS:
        a,b=.12,18.61
        trim.append(_beam([a,_y(model,a,c)-.315,c],[b,_y(model,b,c)-.315,c],ENDWOOD,w=.31,d=.33))
    for s in POST_STATIONS:
        a,b=POST_CROSS
        middle=model[0]
        mid=[s,_y(model,s,middle)-.26,middle]
        for c in (a,b):
            corner=[s,_y(model,s,c)-.32,c]
            trim.append(_beam(corner,mid,WOOD,w=.24,d=.20))
    return trimesh.util.concatenate(trim),posts,trimesh.util.concatenate(trim[beam_start:]),floors


def floats_outside(values,lower,upper):
    return bool((values<lower).any() or (values>upper).any())


def _layout_edits(payload):
    sources=[(payload['LocalFacadePlacements'],True)]
    if 'FacadeBatches' in payload:
        sources.extend((obj,False) for obj in children_by_name(payload['FacadeBatches']).values())
    changes=[]
    deleted=[]
    for item,embedded in sources:
        value=_value(item)
        data=json.loads(value.text)
        entries=data['modules'] if embedded else data
        deleted.extend(r['id'] for r in entries if r['feature']==FEATURE)
        keep=[r for r in entries if r['feature']!=FEATURE]
        if len(keep)!=len(entries):
            if embedded:
                data['modules']=keep
            changes.append((value,data if embedded else keep))
    return changes,deleted


def replay_morrison_hertz_walk(place,manifest,*,split_collision=False):
    place=Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Morrison–Hertz connector requires its original Berkeley frame')
    for name,digest in PHOTO_HASHES.items():
        if checksum(HERE/name)!=digest:
            raise ValueError(f'Morrison–Hertz source changed: {name}')
    transform,footprint=_frame()
    constructed,held=_survey(transform)
    fit=_fit(constructed)
    independent=_fit(held)
    if not footprint.is_valid or abs(fit[3]-independent[3])>.15 or abs(fit[0]-independent[0])>.33:
        raise ValueError('Morrison–Hertz independent roof fit disagrees')
    roof=_roof(fit,footprint)
    source_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    meta=json.loads(value.text)
    if meta['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Morrison–Hertz conversion differs from native package')
    arrays=children_by_name(payload['Geometry'])
    old={row['node']:row for row in meta['meshes'] if row['node'] in OLD}
    if old.keys()!=OLD or any(row['node'].startswith(HOST+'_open_walk') for row in meta['meshes']):
        raise ValueError('Morrison–Hertz original shell differs')
    ground=_ground(meta,arrays,transform)
    wood,posts,beams,floors=_supports(fit,ground)
    edits,deleted=_layout_edits(payload)
    if not deleted:
        raise ValueError('Morrison–Hertz original generic shell placements are missing')

    additions={}
    collider_parts=[('collision',trimesh.util.concatenate([roof,wood]),True)]
    if split_collision:
        # Independent post hulls cannot bridge the open center of the walk.
        collider_parts=[('ceiling_collision',trimesh.util.concatenate([roof,beams]),True),
                        *((f'post_{i:02d}_collision',post,True) for i,post in enumerate(posts,1))]
    for role,mesh,collides in [('roof',roof,False),('timber',wood,False),*collider_parts]:
        name=HOST+'_open_walk_'+role
        _, _, geo, imgs, stage=preview_document(name,SCALE)
        attrs={} if collides else {'vertex_colors':mesh.visual.vertex_colors}
        pack_node(transform,mesh,attrs,np.zeros(3),SCALE,geo,imgs,stage,name,None)
        info,=stage['meshes']
        blob=_native_blob(children_by_name(geo)[info['key']])
        info={**info,'key':name+'_1','walkable':collides}
        if collides:
            info['collisionProxy']=True
        if info['key'] in arrays:
            raise ValueError('Duplicate Morrison–Hertz walkway key')
        _verify_mesh(info,blob,meta)
        additions[role]=(info,blob)

    def mesh(row,blob):
        return from_triangles((geometry_columns(row,blob)[0]+row['center'])*SCALE)
    previous=mesh(old[HOST+'-roof-finish'],_native_blob(arrays[old[HOST+'-roof-finish']['key']]))
    new_roof=mesh(*additions['roof'])
    rays=trimesh.transform_points(held+np.array([0,5.0,0]),transform)
    mask=np.broadcast_to([0,-1,0],rays.shape)
    grade=[]
    for shell in (previous,new_roof):
        observed,ids,_=shell.ray.intersects_location(rays,mask,multiple_hits=False)
        if len(ids)<.97*len(held):
            raise ValueError('Morrison–Hertz roof fails the independent survey hit coverage')
        grade.append(float(np.mean(abs(observed[:,1]-(held[ids,1]-ORIGIN[1])))))
    # Downward queries start above both roofs, so a higher baseline is measured as well.
    if grade[1]>.17 or grade[0]-grade[1]<1.0:
        raise ValueError(f'Morrison–Hertz roof did not improve on held survey: {grade}')

    route=np.array([[s,100.1,c] for s in np.linspace(.38,18.38,64) for c in (-1.0,0.,1.)])
    floor_ray=np.broadcast_to([0,-1,0],route.shape)
    hits,idx,_=ground.ray.intersects_location(route,floor_ray,multiple_hits=False)
    clear=trimesh.transform_points(hits+[0,.07,0],transform)
    proxies=trimesh.util.concatenate([mesh(*additions[role]) for role,_,_ in collider_parts])
    if split_collision:
        for post in posts:
            if post.bounds[0][2]<=1.0 and post.bounds[1][2]>=-1.0:
                raise ValueError('Morrison–Hertz post proxy obstructs the corridor')
    ceilings,indices,_=proxies.ray.intersects_location(clear,np.broadcast_to([0,1,0],clear.shape),multiple_hits=False)
    headroom=ceilings[:,1]-clear[indices,1]
    if len(idx)!=len(route) or len(indices)!=len(route) or headroom.min()<2.8:
        raise ValueError('Morrison–Hertz floor and headroom checks did not pass')
    for row in old.values():
        payload['Geometry'].remove(arrays[row['key']])
    for info,blob in additions.values():
        put_bytes(payload['Geometry'],info['key'],blob)
    for handle,layout in edits:
        handle.text=json.dumps(layout,separators=(',',':'),allow_nan=False)
    meta['meshes']=[row for row in meta['meshes'] if row['node'] not in OLD]+[row for row,_ in additions.values()]
    meta['triangles']=sum(x['faces'] for x in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    return {'feature':FEATURE,'input_place_sha256':source_sha,'place_sha256':digest,
            'removed_nodes':sorted(OLD),'mesh_triangles':{r['node']:r['faces'] for r,_ in additions.values()},
            'removed_generic_placements':deleted,'roof_construction_points':len(constructed),
            'independent_roof_points':len(held),'older_roof_mae_m':grade,'roof_ridge_elevation_m':float(fit[3]),
            'packed_route_checks':len(route),'minimum_headroom_m':float(headroom.min())+.07,
            'post_floor_elevation_range_m':[float(floors.min()),float(floors.max())],
            'packed_collision_parts':len(collider_parts),
            'limits':'The footprint and ridge are measured. Timber spacing and dimensions, trim, and tile color bands are photo approximations.',
            'source_pages':['https://odac.berkeley.edu/wayfinding/campus-buildings/morrison-hall',
                            'https://digicoll.lib.berkeley.edu/record/265182/files/berkeley_space_plan_v2_3.pdf#page=33',
                            'https://www.openstreetmap.org/way/312354278']}
