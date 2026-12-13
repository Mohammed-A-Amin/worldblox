"""Replay only the independently graded Central campus crown-and-trunk replacements."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.terrain_fit import raster_centers
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document


def surface(triangles):
    vertices=triangles.reshape(-1,3)
    return trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)


def replay_central_trees(place, manifest, evidence):
    result=read(evidence/'fitted-central.json'); asset=evidence/'central-fitted-trees.glb'
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(result['origin'],origin) or checksum(asset)!=result['mesh_sha256']:
        raise ValueError('Central campus vegetation source or map frame drifted')
    base_sha=checksum(place); conversion=place.with_name('conversion.json'); prior=conversion.read_bytes()
    tree=ET.parse(place); storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview']); value=_value(payload['manifest']); meta=json.loads(value.text)
    scale=meta['metersPerStud']
    if scale!=.28 or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Central campus native metadata or scale changed')
    geom=payload['Geometry']; arrays=children_by_name(geom)
    keyed={(i['node'],i['chunk']):i for i in meta['meshes']}
    retired=defaultdict(list)
    for record in result['trees']:
        for role in ('stem','crown'):
            old=record[role]; retired[(old['node'],old['chunk'])].extend(old['faces'])
    delta=[]; old_corners=0
    for (label,chunk), indices in retired.items():
        entry=keyed[label,chunk]; blob=_native_blob(arrays[entry['key']])
        if sha256(blob).hexdigest()!=result['stock'][f'{label}:{chunk}'] or len(set(indices))!=len(indices) or entry.get('walkable'):
            raise ValueError('Central campus stock tree partition changed')
        old=geometry_columns(entry,blob); keep=np.ones(entry['faces'],dtype=bool)
        keep[indices]=False
        new,counts=pack_corners([(rows[keep],kind) for rows,kind in zip(old,('<f4','<f4','<f4','u1'))])
        item={**entry,'counts':counts,'faces':int(keep.sum())}
        if not all(np.array_equal(a[keep],b) for a,b in zip(old,geometry_columns(item,new))):
            raise ValueError('Nearby unmodified tree geometry changed')
        geom.remove(arrays[entry['key']]);put_bytes(geom,entry['key'],new)
        meta['meshes'][meta['meshes'].index(entry)]=item
        delta.append(label)
        old_corners+=len(indices)*3
    model=trimesh.load_scene(asset,process=False)
    archive={t['model_key']:t for t in result['trees']}
    expected={k+'_'+part for k in archive for part in ('bark','foliage')}
    if set(model.graph.nodes_geometry)!=expected:
        raise ValueError('Central campus evidence archives disagree with the measured labels')
    _,_,parts,images,stage=preview_document('Measured Central campus woodland',scale)
    for label in sorted(expected):
        pose,key=model.graph[label]; body=model.geometry[key]
        pack_node(pose,body,{'vertex_colors':body.visual.vertex_colors,'vertex_normals':body.vertex_normals},
                  np.zeros(3),scale,parts,images,stage,label,label[:7])
    staged=children_by_name(parts); counts={}; grades=[]; vegetation=[]
    for item in stage['meshes']:
        label=item['node']; key='central-v21-'+label
        if item['chunk']!=1 or key in arrays:
            raise ValueError('Central campus tree node already exists or split out of a tile')
        blob=_native_blob(staged[item['key']])
        triangles=(geometry_columns(item,blob)[0].astype(float)+item['center'])*scale+origin
        vegetation.extend(triangles)
        record=archive[label.rsplit('_',1)[0]]
        if label.endswith('foliage'):
            fit=mesh_heights(surface(triangles),np.asarray(record['heldout_xy']))
            error=float(np.mean(abs(fit-record['heldout_z'])))
            if not np.isfinite(error) or abs(error-record['after_mae_m'])>.0002:
                raise ValueError('Central campus native crown changed independent measurement grade')
            grades.append({'mesh':label,'samples':len(fit),'before_mae_m':record['before_mae_m'],
                           'after_mae_m':error,'observed_plan_area_m2':record['crown_plan_m2'],
                           'ground_photo_informed_color':'NAIP RGB blended with local canopy color'})
        put_bytes(geom,key,blob)
        meta['meshes'].append({**item,'key':key,'walkable':False})
        counts[label]=item['faces']
    _,scenery,_=load_map(Grid(manifest['bounds_wsen']),Path('.cache/osm'),building_passages=True)
    scope=shapely.union_all((shapely.box(543,448,748,575),shapely.box(694,323,850,564)))
    walk=shapely.union_all([f.geometry for f in scenery.features if f.kind in {'road','steps','bridge'}
        and f.geometry.intersects(scope)]).intersection(scope)
    ray=raster_centers(scope.bounds,.48,(.24,.24))
    ray=ray[shapely.intersects_xy(walk,*ray.T)]
    paved=[]
    lo,hi=ray.min(axis=0),ray.max(axis=0)
    for row in meta['meshes']:
        short=row['node'].removeprefix('Collision-')
        if not row.get('walkable') or not short.startswith(tuple(f'r0{r}_c0{c}_' for r in (2,3,4) for c in (3,4,5,6))):
            continue
        if not any(word in short for word in ('ground','brick','concrete','gravel','asphalt','pavers','grinnell')):
            continue
        pos=(geometry_columns(row,_native_blob(arrays[row['key']]))[0].astype(float)+row['center'])*scale+origin
        inside=((pos[:,:,[0,2]].min(axis=1)<hi)&(pos[:,:,[0,2]].max(axis=1)>lo)).all(axis=1)
        paved.extend(pos[inside])
    floor=mesh_heights(surface(np.asarray(paved)),ray)
    plants=np.asarray(vegetation); plants[...,1]*=-1
    undersides=surface(plants);undersides.invert()
    below=-mesh_heights(undersides,ray)-floor
    observed=np.isfinite(below)
    if observed.sum()<12 or float(np.nanmin(below))<2.75:
        raise ValueError('Rebuilt Central campus tree branches clear too little of the native public routes')
    meta['triangles']=sum(item['faces'] for item in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    if checksum(place)!=digest or json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))!=meta:
        raise ValueError('Central campus native vegetation build failed reopen')
    return {'scope':'Central campus Pathway creek-bank tree forms','input_place_sha256':base_sha,'place_sha256':digest,
            'native_mesh_parts':len(meta['meshes']),'native_triangles':meta['triangles'],
            'replaced_stock_nodes':sorted(set(delta)),'replacement_corners_removed':old_corners,
            'mesh_triangles':counts,'tree_count':len(archive),'grades':grades,
            'heldout_samples':sum(g['samples'] for g in grades),'collision_changed':False,
            'walk_route_samples':len(ray),'samples_under_new_foliage':int(observed.sum()),
            'minimum_native_walk_clearance_m':float(np.nanmin(below)),
             'sources':[
                'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
                'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
                'https://gis.wildlife.ca.gov/images/rest/services/Base_Remote_Sensing/NAIP_2022_4Band/ImageServer'],
            'limits':'Tree ownership and branch form are estimated from aerial survey slices. No new tree stems are introduced.'}


if __name__=='__main__':
    print(json.dumps(replay_central_trees(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).resolve().parent),indent=2))
