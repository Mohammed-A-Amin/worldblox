"""Rebuild the WWII Memorial Pool in the frozen northwest Memorial Glade plaza."""
from hashlib import sha256
import json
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
from worldblox.studio_preview import pack_node, preview_document

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'130/ludwig-fountain'))
from native_ludwig import full_mesh, revolved

TILE='r01_c04'
WATER=TILE+'_water_9'
NAME=TILE+'_Memorial-Pool'
CAPPING=((106,104,94),(119,116,104),(157,153,137),(165,160,144),
        (178,174,157),(177,172,157),(144,139,124))
WATER_LEVEL=85.799


def new_pool(center, inner, outer, top):
    n=144; angles=np.arange(n)*2*np.pi/n; d=np.c_[np.cos(angles),np.sin(angles)]
    profile=[(inner+.028,85.51),(outer-.035,85.505),(outer-.012,85.746),(outer,top-.036),
             (outer-.029,top),(inner+.024,top),(inner,top-.026)]
    stone=revolved(center,profile,angles,True)
    noise=(2*np.sin(angles*15)+1.4*np.sin(angles*34)).astype('i2')
    colors=np.repeat(np.asarray(CAPPING,dtype='i2'),n,axis=0)+np.tile(noise,len(profile))[:,None]
    stone.visual.vertex_colors=np.c_[colors,np.full(len(colors),255)].astype('u1')
    boundary=center+inner*d
    points=np.vstack((np.c_[boundary[:,0],np.full(n,WATER_LEVEL),boundary[:,1]],[center[0],WATER_LEVEL,center[1]]))
    water=trimesh.Trimesh(points,np.c_[np.full(n,n),np.roll(np.arange(n),-1),np.arange(n)],process=False)
    assert (water.face_normals[:,1]>.99).all()
    water.visual.vertex_colors=np.tile((67,90,84,255),(len(points),1))
    outputs={NAME+'-stone-rim':stone,WATER:water}
    for sector in range(12):
        begin=sector*2*np.pi/12
        profile=[(inner+.014,85.55),(outer-.015,85.55),(outer-.015,top),(inner+.014,top)]
        wedge=revolved(center,profile,np.linspace(begin,begin+2*np.pi/12,7),False)
        outputs[f'Collision-{NAME}-{sector:02}']=wedge
    return outputs


def apply_memorial_pool(place, manifest, evidence, *, freeze=False):
    place=Path(place); evidence=Path(evidence)
    fitted=read(evidence/'rim-survey.json'); mapped=read(evidence/'map-controls.json')
    center=np.asarray(fitted['center']); inner=fitted['inner_m']; outer=fitted['outer_m']
    top=fitted['observations'][0]['cap_median']; origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(origin,mapped['origin']) or manifest['meters_per_stud']!=.28 or np.linalg.norm(center-mapped['center'])>.6:
        raise ValueError('Memorial Pool geographic registration changed')
    source=checksum(place); conversion=place.with_name('conversion.json'); prior=conversion.read_bytes()
    tree=ET.parse(place); storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview']); value=_value(payload['manifest'])
    meta=json.loads(value.text)
    if json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Memorial Pool native manifest and sidecar have diverged')
    geom=payload['Geometry']; arrays=children_by_name(geom)
    water,=(i for i in meta['meshes'] if i['node']==WATER)
    pins={}
    def read_native(info):
        blob=_native_blob(arrays[info['key']]); pins[f"{info['node']}:{info['chunk']}"]=sha256(blob).hexdigest()
        return (geometry_columns(info,blob)[0].astype(float)+info['center'])*.28+origin

    old_water=read_native(water)
    if len(old_water)!=68 or np.linalg.norm(old_water[:,:,[0,2]]-center,axis=2).max()>3.58:
        raise ValueError('Memorial Pool stock water geometry changed identity')
    surrounding=[]
    for info in meta['meshes']:
        if info['node']!=TILE+'_ground' or not info.get('walkable'):
            continue
        content=_native_blob(arrays[info['key']])
        tri=(geometry_columns(info,content)[0].astype(float)+info['center'])*.28+origin
        keep=((tri[:,:,[0,2]].max(axis=1)>center-5)&(tri[:,:,[0,2]].min(axis=1)<center+5)).all(axis=1)
        if keep.any():
            surrounding.extend(tri[keep])
            pins[f"{info['node']}:{info['chunk']}"]=sha256(content).hexdigest()
    fingerprint=evidence/'native-stock.json'
    if freeze and not fingerprint.exists():
        fingerprint.write_text(json.dumps(pins,indent=2))
    if pins!=read(fingerprint):
        raise ValueError('Memorial Pool local paving fingerprint changed')
    ground=full_mesh(np.asarray(surrounding)); t=np.arange(144)*2*np.pi/144; directions=np.c_[np.cos(t),np.sin(t)]
    rays=np.vstack([center+r*directions for r in np.arange(0,inner+.01,.12)])
    floor=mesh_heights(ground,rays)
    approach=mesh_heights(ground,center+directions*(outer+.39))
    foundation=mesh_heights(ground,center+directions*(outer-.05))
    if not np.isfinite(np.r_[floor,approach,foundation]).all() or floor.max()>=WATER_LEVEL-.006 or foundation.min()<85.55:
        raise ValueError('Memorial Pool water or foundation intersects current plaza geometry')
    near=full_mesh(np.concatenate([np.asarray(surrounding),old_water]))
    held=np.load(evidence/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npy')
    rr=np.linalg.norm(held[:,:2]-center,axis=1)
    held=held[(rr>inner+.04)&(rr<outer-.04)&(held[:,2]>85.74)&(held[:,2]<86.04)]
    if len(held)!=32:
        raise ValueError('Memorial Pool frozen independent scan changed')
    baseline=mesh_heights(near,held[:,:2])
    points=held[:,2]+fitted['observations'][0]['ground_median']-fitted['observations'][1]['ground_median']
    objects=new_pool(center,inner,outer,top)
    _,_,parts,images,stage=preview_document('WWII Memorial Pool',.28)
    for name,body in objects.items():
        options={'vertex_colors':body.visual.vertex_colors} if body.visual.kind=='vertex' else {}
        pack_node(np.eye(4),body,options,-origin,.28,parts,images,stage,name,TILE)
    source_blobs=children_by_name(parts)
    mesh_counts={}
    for item in stage['meshes']:
        name=item['node']; key=('memorial152-'+name) if name!=WATER else water['key']
        if item['chunk']!=1 or name in mesh_counts or (key in arrays and name!=WATER):
            raise ValueError('Memorial Pool repeated or exceeded native mesh limit')
        blob=_native_blob(source_blobs[item['key']])
        decoded=(geometry_columns(item,blob)[0].astype(float)+item['center'])*.28+origin
        collider=name.startswith('Collision-')
        if collider:
            vertices,faces=np.unique(decoded.reshape(-1,3),axis=0,return_inverse=True)
            match=trimesh.Trimesh(vertices,faces.reshape(-1,3),process=False)
            radius=np.linalg.norm(vertices[:,[0,2]]-center,axis=1)
            if not match.is_volume or not (radius.min()>inner and radius.max()<outer):
                raise ValueError('Memorial Pool coping collider is not a bounded closed wedge')
        elif name==WATER:
            if not np.allclose(decoded[:,:,1],WATER_LEVEL,atol=.0001):
                raise ValueError('The Memorial Pool water surface is not level')
            geom.remove(arrays[water['key']]);meta['meshes'].remove(water)
        else:
            corrected=mesh_heights(full_mesh(decoded),held[:,:2])
        put_bytes(geom,key,blob)
        meta['meshes'].append({**item,'key':key,'walkable':collider,**({'collisionProxy':True} if collider else {})})
        mesh_counts[name]=item['faces']
    error_baseline=float(np.mean(abs(baseline-points))); error_final=float(np.mean(abs(corrected-points)))
    if not np.isfinite([error_baseline,error_final]).all() or error_final>error_baseline*.75:
        raise ValueError(f'Packed ground reference comparison failed: {error_baseline=}, {error_final=}')
    meta['triangles']=sum(item['faces'] for item in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    if checksum(place)!=digest or json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))!=meta:
        raise ValueError('Memorial Pool package failed native readback')
    return {'landmark':'WWII Memorial Pool, northwest Memorial Glade','tile':TILE,'source_place_sha256':source,'place_sha256':digest,
            'native_mesh_parts':len(meta['meshes']),'native_triangles':meta['triangles'],'mesh_triangles':mesh_counts,
            'diameter_m':outer*2,'inside_diameter_m':inner*2,'cap_navd88_m':top,'level_water_navd88_m':WATER_LEVEL,
            'native_ground_inside_max_navd88_m':float(floor.max()),'stock_approach_ray_count':len(approach),
            'stone_rim_height_above_approach_m':[float((top-approach).min()),float((top-approach).max())],
            'fit_cap_primary_samples':fitted['observations'][0]['cap_count'],'reference_cap_samples':len(held),
            'reference_mae_before_m':error_baseline,'reference_mae_after_m':error_final,
            'collider_sectors':sum(k.startswith('Collision-') for k in mesh_counts),
            'ground_photo':'https://www.berkeley.edu/wp-content/uploads/2024/04/memorialPool.jpg',
            'campus_source':'https://www.berkeley.edu/map/memorial-pool/','map_source':'https://www.openstreetmap.org/way/128463532',
            'limits':'Coping side profile and static water level are estimated. Existing native ground collision is retained beneath the water.'}


if __name__=='__main__':
    print(json.dumps(apply_memorial_pool(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).resolve().parent,
          freeze='--freeze' in sys.argv),indent=2))
