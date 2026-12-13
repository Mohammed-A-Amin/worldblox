"""Apply the guarded, measured Greek Theatre frontage to a compatible native place."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from stage import OPENINGS, metric
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

HOST='r01_c07_w431122954_0_0_0_building'
PILASTERS='r01_c07_w431122954_0_0_0_pilasters'
DECK='r01_c07_w431122967_0_0_0_building'
BOWL='r01_c07_w24025050.0_0_0_0_building'
SHA='e5d1aee2b9d0e067d08939a90918ea68913982a51c792ac6b8f3631a10ff4995'
PREFIX='r01_c07_greek_stage_measured_'


def _geometry(triangles):
    points=np.asarray(triangles).reshape(-1,3)
    return trimesh.Trimesh(points,np.arange(len(points)).reshape(-1,3),process=False)


def _halfplane(polygon, axis, limit, sign):
    output=[]
    for a,b in zip(np.roll(polygon,1,axis=0),polygon):
        da,db=sign*(a[axis]-limit),sign*(b[axis]-limit)
        if (da>=0)!=(db>=0):
            output.append(a+(b-a)*da/(da-db))
        if db>=0:
            output.append(b)
    return np.asarray(output)


def _remove_volume(attrs, triangles, low, high):
    low,high=np.asarray(low),np.asarray(high)
    selected=((triangles.max(axis=1)>low)&(triangles.min(axis=1)<high)).all(axis=1)
    columns=np.concatenate((triangles,*attrs),axis=2)
    keep=list(columns[~selected])
    removed=0
    for triangle in columns[selected]:
        polygon=triangle
        for axis in range(3):
            for limit,sign in ((low[axis],1),(high[axis],-1)):
                outside=_halfplane(polygon,axis,limit,-sign)
                for index in range(1,len(outside)-1):
                    tri=outside[[0,index,index+1]]
                    if np.linalg.norm(np.cross(tri[1,:3]-tri[0,:3],tri[2,:3]-tri[0,:3]))>1e-8:
                        keep.append(tri)
                polygon=_halfplane(polygon,axis,limit,sign)
                if len(polygon)<3:
                    break
            if len(polygon)<3:
                break
        if len(polygon)>=3:
            removed+=1
    kept=np.asarray(keep)
    offsets=np.cumsum([column.shape[-1] for column in attrs])[:-1]
    result=np.split(kept[:,:,3:],offsets,axis=2)
    if len(result)==4:
        result[-1]=np.rint(result[-1])
    return kept[:,:,:3],result,removed


def _hits(triangles, xy):
    a,b,c=triangles.transpose(1,0,2)
    ab,ac,offset=b-a,c-a,np.asarray(xy)-a[:,:2]
    d=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
    valid=abs(d)>1e-9
    s=(offset[valid,0]*ac[valid,1]-offset[valid,1]*ac[valid,0])/d[valid]
    t=(ab[valid,0]*offset[valid,1]-ab[valid,1]*offset[valid,0])/d[valid]
    interior=(s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)
    return (a[valid,2]+s*ab[valid,2]+t*ac[valid,2])[interior]


def apply_greek_stage(place, manifest, evidence):
    """Swap the central visual face and add three bounded physical recesses."""
    place=Path(place)
    evidence=Path(evidence)
    p=read(evidence/'stage-placement.json')
    path=evidence/'greek-stage-local.glb'
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    if checksum(path)!=SHA or not np.allclose(origin,p['p516_assembled_origin_east_up_south_m'],atol=1e-7,rtol=0):
        raise ValueError('Greek stage asset or geographic frame differs from measured placement')
    matrix=np.asarray(p['local_to_regional_east_up_south_m'])
    matrix[:3,3]-=origin
    inverse=np.linalg.inv(matrix)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    input_sha=checksum(place)
    tree=ET.parse(place)
    store=children_by_name(tree.getroot())['ReplicatedStorage']
    workspace=children_by_name(children_by_name(store)['WorldbloxPreview'])
    value=_value(workspace['manifest'])
    meta=json.loads(value.text)
    parts=meta['meshes']; scale=meta['metersPerStud']
    if json.loads(prior)!={'place':place.name,**meta} or scale!=.28:
        raise ValueError('Greek stage native manifest or scale mismatch')
    arrays=children_by_name(workspace['Geometry'])
    if any(row['node'].startswith(PREFIX) or row['node']=='Collision-'+HOST for row in parts):
        raise ValueError('Greek stage package already has a measured frontage or proxy')
    wanted={info['node']:info for info in parts if info['node'] in {HOST,PILASTERS,DECK,BOWL}}
    if set(wanted)!={HOST,PILASTERS,DECK,BOWL} or tuple(wanted[key]['faces'] for key in (HOST,PILASTERS,DECK))!=(68,570,28):
        raise ValueError('Greek stage original body, deck or pilasters have changed')

    def stage_frame(info):
        pairs=[column.astype(float) for column in geometry_columns(info,_native_blob(arrays[info['key']]))]
        v=(pairs[0]+info['center'])*scale
        return pairs,trimesh.transform_points(v.reshape(-1,3),inverse).reshape(-1,3,3)

    _,deck=stage_frame(wanted[DECK])
    if abs(deck[:,:,1].max())>.01:
        raise ValueError('Measured Greek stage placement does not sit on the current deck')
    source=read(evidence/'readback.json')['stage']['probes']
    original=[]
    after=[]
    replacements=[]
    for name, z0,z1 in ((HOST,-.12,.15),(PILASTERS,-.06,.33)):
        info=wanted[name]
        attrs,local=stage_frame(info)
        original.append(local)
        clipped,values,removed=_remove_volume(attrs,local,[-20.1658,-.0001,z0],[20.1658,12.5371,z1])
        if not removed:
            raise ValueError(f'Measured Greek stage must replace overlapping original face at {name}')
        types=['<f4','<f4','<f4','u1'][:len(values)]
        blob,counts=pack_corners(list(zip(values,types,strict=True)))
        replacements.append((info,{**info,'counts':counts,'faces':len(clipped),'walkable':False},blob))
        after.append(clipped)
    raw_original=np.concatenate(original)
    if not all(((_hits(raw_original,row['stage_xy_m'])>-.3).any()) for row in source):
        raise ValueError('Greek stage frontage already allows one or more measured portal probes')

    asset=trimesh.load_scene(path,process=False)
    controls=asset.to_geometry()
    if len(asset.graph.nodes_geometry)!=13 or len(controls.faces)!=828 or not controls.is_watertight:
        raise ValueError('Unexpected measured Greek stage mesh topology')
    visual=np.concatenate([*after,controls.triangles])
    for row in source:
        xy=row['stage_xy_m']
        before=_hits(raw_original,xy)
        changed=_hits(visual,xy)
        if (changed>-.75).any()!=(row['purpose']=='adjacent wall'):
            raise ValueError(f'Measured Greek stage portal visibility failed at {xy}')
        if not np.allclose(np.sort(before[before<-1]),np.sort(changed[changed<-1]),atol=.0001):
            raise ValueError('Measured Greek stage must preserve the rear envelope')

    collision=_geometry(original[0]);collision.merge_vertices(digits_vertex=5)
    if collision.volume<0: collision.invert()
    if not collision.is_volume:
        raise ValueError('Native Greek stage collision source is not closed')
    cutters=[]
    for left,top,right,bottom in OPENINGS:
        x0,y1=metric(left,top); x1,_=metric(right,bottom)
        cutters.append(trimesh.creation.box(bounds=[[x0,-.032,-.86],[x1,y1,1.0]]))
    collision=trimesh.boolean.difference([collision,*cutters],engine='manifold')
    if not collision.is_volume:
        raise ValueError('Registered Greek portal recesses leave unsealed collision')
    for row in source:
        nearest=np.max(_hits(collision.triangles,row['stage_xy_m']),initial=-np.inf)
        target=-.86 if row['purpose']=='opening' else 0.0
        if abs(nearest-target)>.018:
            raise ValueError('Registered Greek portal collision depth differs from intended exterior')

    _,_,scratch_arrays,scratch_images,staged=preview_document('Greek stage measured frontage',scale)
    for name in sorted(asset.graph.nodes_geometry):
        pose,key=asset.graph[name]; mesh=asset.geometry[key]
        pack_node(matrix@pose,mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),scale,
            scratch_arrays,scratch_images,staged,PREFIX+name,'r01_c07')
    pack_node(matrix,collision,{},np.zeros(3),scale,scratch_arrays,scratch_images,staged,'Collision-'+HOST,'r01_c07')
    new=children_by_name(scratch_arrays)
    existing={entry['key'] for entry in parts}
    removed_faces={old['node']:old['faces']-info['faces'] for old,info,_ in replacements}
    for old,info,blob in replacements:
        workspace['Geometry'].remove(arrays[info['key']]);put_bytes(workspace['Geometry'],info['key'],blob)
        parts[parts.index(old)]=info
    for info in staged['meshes']:
        key='greek07-'+info['node']+'-'+str(info['chunk'])
        if key in existing or info['maps']:
            raise ValueError('Greek stage patch would replace a non-target payload')
        blob=_native_blob(new[info['key']]);put_bytes(workspace['Geometry'],key,blob)
        item={**info,'key':key,'walkable':info['node']=='Collision-'+HOST}
        if item['walkable']: item['collisionProxy']=True
        parts.append(item)
    meta['triangles']=sum(info['faces'] for info in parts)
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    final_sha=_publish(place,tree,meta,conversion,prior)
    reopened=json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))
    assert reopened==meta and checksum(place)==final_sha
    return {'feature':'w431122954','input_place_sha256':input_sha,'place_sha256':final_sha,
        'asset_sha256':SHA,'triangle_count':meta['triangles'],'mesh_parts':len(parts),
        'mesh_triangles':{info['node']:info['faces'] for info in staged['meshes']},
        'replaced_host_triangles_delta':removed_faces,'measured_openings':3,'cleared_portal_probes':15,
        'solid_flanking_probes':9,'collision_recess_depth_m':.86,
        'scope':'Measured central front wall and 12 engaged columns; preserve the stage deck, open bowl, wings and rear envelope. Portal collision reaches 0.86 m into bounded exterior recesses.'}


if __name__=='__main__':
    place=Path(sys.argv[1])
    print(json.dumps(apply_greek_stage(place,read_manifest(Path(sys.argv[2])),Path(__file__).parent),indent=2))
