"""Replace the mapped placeholder pool and add the survey-fitted Ludwig seat wall."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

TILE = 'r04_c04'
STOCK = TILE+'_water_8'
RIM = TILE+'_Ludwig-Fountain-seat-wall'
WATER = TILE+'_Ludwig-Fountain-water'
COLOR = ((131,121,101),(143,131,111),(168,155,128),(183,170,145),
         (190,176,150),(181,168,143),(151,139,116),(131,121,101))


def full_mesh(points):
    xyz = points.reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)


def revolved(centre, profile, angles, closed_arc):
    c,s = np.cos(angles),np.sin(angles)
    count = len(angles)
    verts = np.vstack([np.c_[centre[0]+c*r,np.full(count,y),centre[1]+s*r] for r,y in profile])
    faces = []
    for band in range(len(profile)):
        following = (band+1)%len(profile)
        for n in range(count if closed_arc else count-1):
            m = (n+1)%count
            a,b = band*count+n,band*count+m
            c,d = following*count+n,following*count+m
            faces += [(a,b,c),(b,d,c)]
    if not closed_arc:
        for i in range(1,len(profile)-1):
            faces += [(0,i*count,(i+1)*count),(count-1,(i+2)*count-1,(i+1)*count-1)]
    mesh = trimesh.Trimesh(verts,faces,process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError('Fountain wall assembly is open')
    return mesh


def make_meshes(center, inner, outer, top, wet):
    n=144; theta=np.arange(n)*2*np.pi/n
    profile=[(inner+.035,83.045),(outer-.067,83.045),(outer-.067,83.232),
             (outer,83.247),(outer,top-.027),(outer-.024,top),(inner+.023,top),(inner,top-.028)]
    rim=revolved(center,profile,theta,True)
    angle=np.arange(n)*2*np.pi/n
    warm_variation=(1.9*np.sin(angle*13)+1.2*np.sin(angle*35)).astype('i2')
    rgb=np.repeat(np.asarray(COLOR,dtype='i2'),n,axis=0)+np.tile(warm_variation,len(profile))[:,None]
    rim.visual.vertex_colors=np.c_[rgb,np.full(len(rgb),255)].astype('u1')
    points=np.c_[center[0]+inner*np.cos(theta),np.full(n,wet),center[1]+inner*np.sin(theta)]
    points=np.vstack((points,[center[0],wet,center[1]]))
    water=trimesh.Trimesh(points,np.c_[np.full(n,n),np.roll(np.arange(n),-1),np.arange(n)],process=False)
    water.visual.vertex_colors=np.tile((83,122,129,255),(len(points),1))
    if not (water.face_normals[:,1]>.99).all():
        raise ValueError('Fountain water faces away from the viewing side')
    volumes={}
    bands=[(inner+.01,83.065),(outer-.02,83.065),(outer-.02,top),(inner+.01,top)]
    for wedge in range(12):
        begin=wedge*2*np.pi/12
        name=f'Collision-{TILE}_Ludwig-Fountain-rim-{wedge:02}'
        volumes[name]=revolved(center,bands,np.linspace(begin,begin+2*np.pi/12,7),False)
    return {RIM:rim,WATER:water,**volumes}


def apply_ludwig_fountain(place, manifest, evidence, *, freeze=False):
    place=Path(place); evidence=Path(evidence)
    origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=manifest['meters_per_stud']
    fitted=read(evidence/'rim-survey.json'); mapped=read(evidence/'map-controls.json')
    center=np.asarray(fitted['center']); inner=fitted['inner_m']; outer=fitted['outer_m']
    top=fitted['observations'][0]['cap_median']; wet=83.329
    if scale!=.28 or not np.array_equal(origin,mapped['origin']) or np.linalg.norm(center-mapped['center'])>.15:
        raise ValueError('Ludwig survey uses a different geographic frame')
    start=checksum(place)
    conversion=place.with_name('conversion.json'); reference=conversion.read_bytes()
    tree=ET.parse(place); meta_folder=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(meta_folder)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if json.loads(reference)!={'place':place.name,**meta}:
        raise ValueError('Fountain source metadata disagrees with the native place')
    geometry=payload['Geometry']; arrays=children_by_name(geometry)
    stock,=(i for i in meta['meshes'] if i['node']==STOCK)
    data=_native_blob(arrays[stock['key']]); signature=sha256(data).hexdigest()
    pins=evidence/'native-water-source.json'
    if freeze and not pins.exists():
        pins.write_text(json.dumps({'sha256':signature,'center':stock['center'],'faces':stock['faces']},indent=2))
    if read(pins)!={'sha256':signature,'center':stock['center'],'faces':stock['faces']}:
        raise ValueError('Mapped Ludwig placeholder has changed')
    all_columns=geometry_columns(stock,data)
    vertices=(all_columns[0].astype(float)+stock['center'])*scale+origin
    radius=np.linalg.norm(vertices[:,:,[0,2]]-center,axis=2)
    select=(radius<3.19).all(axis=1)
    if select.sum()!=88 or not ((radius<3.19).any(axis=1)==select).all():
        raise ValueError('Mapped Ludwig placeholder is not an independent 88-face pool')
    ground=[]
    for item in meta['meshes']:
        if item['node']!=TILE+'_ground':
            continue
        local=(geometry_columns(item,_native_blob(arrays[item['key']]))[0].astype(float)+item['center'])*scale+origin
        inside=((local[:,:,[0,2]].min(axis=1)<center+5)&(local[:,:,[0,2]].max(axis=1)>center-5)).all(axis=1)
        ground.extend(local[inside])
    ground=np.asarray(ground)
    test_angles=np.linspace(0,2*np.pi,72,endpoint=False); direction=np.c_[np.cos(test_angles),np.sin(test_angles)]
    approach=mesh_heights(full_mesh(ground),center+(outer+.65)*direction)
    floor=mesh_heights(full_mesh(ground),center+(outer-.04)*direction)
    if not np.isfinite(approach).all() or not (floor>83.065).all() or not (.28<min(top-approach)<.60):
        raise ValueError('Fountain seat wall no longer joins the current walkable plaza safely')
    old_mesh=full_mesh(np.concatenate((ground,vertices[select])))
    # November 2018–2019 independent airborne return points, with higher samples at the cap.
    hold=np.load(evidence/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npy')
    rr=np.linalg.norm(hold[:,:2]-center,axis=1)
    keep=(rr>inner+.04)&(rr<outer-.04)&(hold[:,2]>83.43)&(hold[:,2]<83.8)
    hold=hold[keep]
    if len(hold)!=29:
        raise ValueError('Frozen Ludwig survey holdout changed')
    # Compensate flight elevation discrepancy using unrelated paved ground surrounding the basin.
    bias=fitted['observations'][0]['ground_median']-fitted['observations'][1]['ground_median']
    obs=hold[:,2]+bias
    baseline=mesh_heights(old_mesh,hold[:,:2])
    objects=make_meshes(center,inner,outer,top,wet)
    _,_,new_meshes,images,stage=preview_document('Ludwig Fountain',scale)
    for label,shape in objects.items():
        authored={'vertex_colors':shape.visual.vertex_colors} if shape.visual.kind=='vertex' else {}
        pack_node(np.eye(4),shape,authored,-origin,scale,new_meshes,images,stage,label,TILE)
    additions=children_by_name(new_meshes)
    selected_faces={}
    row_water=None
    for entry in stage['meshes']:
        label=entry['node']; key='ludwig130-'+label
        if key in arrays or entry['chunk']!=1 or label in selected_faces:
            raise ValueError('Fountain meshes exceeded their native bounds or were already applied')
        packed = _native_blob(additions[entry['key']])
        decoded=(geometry_columns(entry,packed)[0].astype(float)+entry['center'])*scale+origin
        if label==RIM:
            fitted_top=mesh_heights(full_mesh(decoded),hold[:,:2])
        elif label==WATER:
            row_water=decoded
        else:
            nodes,indices=np.unique(decoded.reshape(-1,3),axis=0,return_inverse=True)
            proxy=trimesh.Trimesh(nodes,indices.reshape(-1,3),process=False)
            distance=np.linalg.norm(nodes[:,[0,2]]-center,axis=1)
            if not proxy.is_volume or distance.min()<inner or distance.max()>outer:
                raise ValueError('Packed fountain collider crossed the basin or plaza')
            entry={**entry,'walkable':True,'collisionProxy':True}
        put_bytes(geometry,key,packed)
        meta['meshes'].append({'walkable':False,**entry,'key':key})
        selected_faces[label]=entry['faces']
    if row_water is None or not np.allclose(row_water[...,1],wet,atol=.0001):
        raise ValueError('Packed water is not level')
    before=float(abs(baseline-obs).mean()); after=float(abs(fitted_top-obs).mean())
    if not np.isfinite([before,after]).all() or after>.09 or after>before*.45:
        raise ValueError(f'Packed Ludwig rim did not improve the independent profile: {before=}, {after=}')
    formats=('<f4','<f4','<f4','u1')
    old_blob,counts=pack_corners([(column[~select],fmt) for column,fmt in zip(all_columns,formats)])
    replacement={**stock,'faces':int((~select).sum()),'counts':counts}
    kept=geometry_columns(replacement,old_blob)
    if not all(np.array_equal(column[~select],after) for column,after in zip(all_columns,kept)):
        raise ValueError('Unrelated water mesh faces changed')
    geometry.remove(arrays[stock['key']]); put_bytes(geometry,stock['key'],old_blob)
    meta['meshes'][meta['meshes'].index(stock)]=replacement
    meta['triangles']=sum(entry['faces'] for entry in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    result=_publish(place,tree,meta,conversion,reference)
    if json.loads(next(contents for _,contents in streamed_values(place,{'manifest'})))!=meta or checksum(place)!=result:
        raise ValueError('Packed Ludwig result failed reopen')
    return {'landmark':"Ludwig's Fountain",'scope':'Measured stone seat wall and basin, static water',
            'source_place_sha256':start,'place_sha256':result,'tile':TILE,
            'floor_minimum_above_foundation_m':float(min(floor)-83.065),
            'plaza_control_samples':len(approach),'collider_sectors':12,
            'plaza_to_rim_height_m':[float(min(top-approach)),float(max(top-approach))],
            'diameter_m':outer*2,'inside_diameter_m':inner*2,'rim_navd88_m':top,'pool_navd88_m':wet,
            'native_mesh_parts':len(meta['meshes']),'native_triangles':meta['triangles'],
            'other_water_faces_retained':replacement['faces'],'mesh_triangles':selected_faces,
            'holdout':{'samples':len(hold),'flight_adjustment_m':bias,'baseline_mae_m':before,'packed_mae_m':after},
            'survey':fitted,'ground_photo':'https://commons.wikimedia.org/wiki/File:Ludwig%27s_Fountain_and_the_Golden_Bear_Caf%C3%A9.jpg',
            'sources':['https://www.openstreetmap.org/node/2192297015','https://capitalstrategies.berkeley.edu/sites/default/files/2004_-_landscape_master_plan.pdf#page=50'],
            'limits':'Water level and stone profile tolerances are approximated. Water is static and jets are not modeled.'}


if __name__=='__main__':
    data=Path(__file__).resolve().parent
    print(json.dumps(apply_ludwig_fountain(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),data,freeze='--freeze' in sys.argv),indent=2))
