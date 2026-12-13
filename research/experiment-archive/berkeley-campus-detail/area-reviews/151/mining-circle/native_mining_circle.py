"""Reconstruct the surveyed Mining Circle basin and six Rondo II steel rings."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point, Polygon
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

TILE='r01_c06'
VISUAL_SOURCES={TILE+'_ground',TILE+'_grass_4'}
ASSET='Mining-Circle'
FORMATS=('<f4','<f4','<f4','u1')


def basin_objects(center, radius, rings, assembly):
    def material(color, rough, metal):
        return TextureVisuals(material=PBRMaterial(baseColorTexture=Image.new('RGB',(8,8),color),
            metallicRoughnessTexture=Image.new('RGB',(8,8),(255,rough,metal)), metallicFactor=1.,roughnessFactor=1.))

    def radial(n,r,y):
        theta=np.linspace(0,2*np.pi,n,endpoint=False)
        return np.c_[center[0]+r*np.cos(theta),np.full(n,y),center[1]+r*np.sin(theta)]

    n=160
    profile=((radius-.20,105.48),(radius+.11,105.54),(radius+.11,105.897),
             (radius+.075,105.926),(radius-.17,105.926),(radius-.20,105.898))
    rings_of_vertices=np.vstack([radial(n,r,y) for r,y in profile])
    faces=[]; index=np.arange(n); next_index=np.roll(index,-1)
    for j in range(len(profile)):
        lo=j*n; hi=((j+1)%len(profile))*n
        faces.extend(np.c_[lo+index,lo+next_index,hi+index])
        faces.extend(np.c_[lo+next_index,hi+next_index,hi+index])
    cop=trimesh.Trimesh(rings_of_vertices,faces,process=False);cop.fix_normals()
    assert cop.is_volume
    cop.visual=material((195,190,176),204,0)
    water_points=np.vstack((radial(n,radius-.193,105.705),[center[0],105.705,center[1]]))
    water=trimesh.Trimesh(water_points,np.c_[np.full(n,n),next_index,index],process=False)
    water.visual=material((60,79,80),58,28)
    assert (water.face_normals[:,1]>.99).all()
    output={TILE+'_'+ASSET+'-stone-coping':cop,TILE+'_'+ASSET+'-water':water}
    for j,p in enumerate(rings,1):
        torus=trimesh.creation.torus(major_radius=p[6],minor_radius=.054,major_sections=128,minor_sections=12)
        transform=trimesh.geometry.align_vectors([0,0,1],p[3:6]); transform[:3,3]=assembly+p[:3]
        torus.apply_transform(transform)
        torus.visual=material((187,193,197),87,205)
        assert torus.is_volume
        output[f'{TILE}_{ASSET}-Rondo-II-{j}']=torus
    return output


def trim_surface(columns, position, cutter):
    """Subtract a mapped circle only from visual triangles, interpolating original attributes."""
    xy=position[:,:,[0,2]]
    b=np.asarray(cutter.bounds)
    candidates=((xy.max(axis=1)>=b[:2])&(xy.min(axis=1)<=b[2:])).all(axis=1)
    retained=np.ones(len(xy),dtype=bool)
    boundaries=[]
    for idx in np.flatnonzero(candidates):
        source=Polygon(xy[idx])
        if source.area<1e-8 or not source.intersects(cutter):
            continue
        near=source.intersection(cutter)
        if near.area<1e-8:
            continue
        retained[idx]=False
        rest=source.difference(cutter)
        if rest.area<1e-8:
            continue
        pieces=shapely.get_parts(shapely.constrained_delaunay_triangles(rest))
        p=np.asarray([np.asarray(t.exterior.coords)[:3] for t in pieces if t.area>1e-9])
        base=xy[idx,0]
        uv=np.linalg.solve((xy[idx,1:]-base).T,(p-base).reshape(-1,2).T).T.reshape(-1,3,2)
        weights=np.dstack((1-uv.sum(axis=2),uv))
        a=xy[idx,1]-xy[idx,0]; bb=xy[idx,2]-xy[idx,0]
        w=weights@xy[idx]; s=w[:,1]-w[:,0]; t=w[:,2]-w[:,0]
        swapped=(s[:,0]*t[:,1]-s[:,1]*t[:,0])*(a[0]*bb[1]-a[1]*bb[0])<0
        weights[swapped]=weights[swapped][:,[0,2,1]]
        boundaries.append((idx,weights))
    if retained.all():
        return None
    updated=[]
    for column,fmt in zip(columns,FORMATS):
        additions=[weights@column[idx] for idx,weights in boundaries]
        data=np.concatenate([column[retained],*additions])
        if fmt=='u1':
            data=np.rint(data).clip(0,255)
        updated.append((data,fmt))
    return updated, int(retained.sum())


def apply_mining_circle(place, manifest, evidence, *, freeze=False):
    place=Path(place); evidence=Path(evidence)
    frame=read(evidence/'map-controls.json'); fit=read(evidence/'rondo-fit.json')
    center=np.asarray(frame['center']); radius=float(frame['outer_radius'])
    origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=manifest['meters_per_stud']
    if scale!=.28 or not np.array_equal(frame['origin'],origin) or frame['tile']!=TILE or len(fit['ring_axes'])!=6:
        raise ValueError('Mining Circle sources use a different native mapping')
    source_sha=checksum(place); conversion=place.with_name('conversion.json'); previous=conversion.read_bytes()
    tree=ET.parse(place); storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if json.loads(previous)!={'place':place.name,**meta}:
        raise ValueError('Mining Circle native metadata has diverged')
    geom=payload['Geometry']; arrays=children_by_name(geom)
    pins={}; trimmed=[]; native_surface=[]
    cutter=Point(center).buffer(radius+.035,quad_segs=40)
    for entry in meta['meshes']:
        if entry['node'] not in VISUAL_SOURCES or entry.get('walkable') or entry.get('collisionProxy'):
            continue
        blob=_native_blob(arrays[entry['key']]); columns=geometry_columns(entry,blob)
        pos=(columns[0].astype(float)+entry['center'])*scale+origin
        change=trim_surface(columns,pos,cutter)
        if change is None:
            continue
        if entry['node']==TILE+'_ground':
            native_surface.extend(pos)
        identity=f"{entry['node']}:{entry['chunk']}"
        pins[identity]=sha256(blob).hexdigest()
        replacement,retained=change
        mesh_blob,counts=pack_corners(replacement)
        trimmed.append((entry,{**entry,'faces':len(replacement[0][0]),'counts':counts},mesh_blob,retained))
    pin_file=evidence/'native-stock.json'
    if freeze and not pin_file.exists():
        pin_file.write_text(json.dumps(pins,indent=2))
    if len(pins)<3 or pins!=read(pin_file):
        raise ValueError('Mining Circle terrain geometry differs from the verified local patch')
    rings=np.asarray(fit['ring_axes']); assembly=np.asarray(fit['metric_origin'])
    held=np.load(evidence/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npy')[:,[0,2,1]]
    mask=(np.linalg.norm(held[:,[0,2]]-center,axis=1)<4.7)&(held[:,1]>105.92)&(held[:,1]<110.2)
    held=held[mask]
    if len(held)!=10:
        raise ValueError('Mining Circle independent survey changed')
    native_surface=np.asarray(native_surface); geometry=np.asarray(native_surface).reshape(-1,3)
    baseline=mesh_heights(trimesh.Trimesh(geometry,np.arange(len(geometry)).reshape(-1,3),process=False),held[:,[0,2]])

    _,_,stage_geom,stage_images,stage=preview_document('Mining Circle',scale)
    for name,body in basin_objects(center,radius,rings,assembly).items():
        body.visual.uv=(body.vertices[:,[0,2]]-center)*.25
        pack_node(np.eye(4),body,{'vertex_normals':body.vertex_normals},-origin,scale,stage_geom,stage_images,stage,name,TILE)
    texture_nodes=children_by_name(stage_images)
    for key,shape in stage['images'].items():
        if key not in meta['images']:
            put_bytes(payload['Images'],key,_native_blob(texture_nodes[key]))
            meta['images'][key]=shape
    staged=children_by_name(stage_geom)
    candidates=[]; counts={}
    for entry in stage['meshes']:
        label=entry['node']; key='mining151-'+label
        if label in counts or entry['chunk']!=1 or key in arrays:
            raise ValueError('Mining Circle unexpectedly split or already applied')
        blob=_native_blob(staged[entry['key']])
        pos=(geometry_columns(entry,blob)[0].astype(float)+entry['center'])*scale+origin
        if 'Rondo' in label:
            candidates.extend(pos.reshape(-1,3))
        put_bytes(geom,key,blob)
        counts[label]=entry['faces']
        meta['meshes'].append({'walkable':False,**entry,'key':key})
    candidates=np.asarray(candidates)
    if len(counts)!=8 or np.linalg.norm(candidates[:,[0,2]]-center,axis=1).max()>radius-2:
        raise ValueError('Mining Circle artwork exceeds its measured basin')
    raw_fit=cKDTree(candidates).query(held)[0]
    original_delta=abs(held[:,1]-baseline)
    if not np.isfinite(original_delta).all() or float(np.median(raw_fit))>.17 or (raw_fit<.20).sum()<8:
        raise ValueError('Packed artwork did not match the held-out survey')
    replacements=[]
    for old,new,blob,retained in trimmed:
        geom.remove(arrays[old['key']]);put_bytes(geom,new['key'],blob)
        meta['meshes'][meta['meshes'].index(old)]=new
        replacements.append({'node':old['node'],'chunk':old['chunk'],'before':old['faces'],'after':new['faces'],'retained':retained})
    meta['triangles']=sum(entry['faces'] for entry in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    final=_publish(place,tree,meta,conversion,previous)
    if json.loads(next(contents for _,contents in streamed_values(place,{'manifest'})))!=meta or checksum(place)!=final:
        raise ValueError('Mining Circle package failed native readback')
    return {'landmark':'Hearst Mining Circle and Rondo II','source_place_sha256':source_sha,'place_sha256':final,
        'native_mesh_parts':len(meta['meshes']),'native_triangles':meta['triangles'],'mesh_triangles':counts,
        'pool_center_east_south_m':center.tolist(),'pool_diameter_m':2*radius,'ring_count':len(rings),
        'artwork_native_bounds_m':np.ptp(candidates,axis=0).tolist(),'visual_terrain_clips':replacements,'collision_changed':False,
        'heldout':{'samples':len(held),'native_artwork_surface_median_distance_m':float(np.median(raw_fit)),
            'within_20_cm':int((raw_fit<.20).sum()),'old_plaza_vertical_gap_median_m':float(np.median(original_delta))},
        'sources':['https://www.openstreetmap.org/way/128463203','https://pgadesign.com/projects/uc-berkeley-mining-circle-restoration/',
            'https://inspire.berkeley.edu/o/graduate-students-at-the-center-of-interconnected-circles/',
            'https://publicartatcal.wordpress.com/2017/04/19/rondo/',
            'https://news.berkeley.edu/2013/12/10/mining-circle-sculpture-finds-a-permanent-home-on-campus/'],
        'limits':'Basin coping profile and static water level are estimated, published art is credited to Bruce Beasley. Existing walkable ground collision is retained under the basin.'}


if __name__=='__main__':
    print(json.dumps(apply_mining_circle(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).resolve().parent,
        freeze='--freeze' in sys.argv),indent=2))
