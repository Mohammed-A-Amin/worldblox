"""Install the measured Birge roof recess into an existing native place."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from surveyed_crossings import checksum
from worldblox.architectural_materials import metric_uv
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
HOST = 'r02_c05_w24024501_0_0_0_building'
CAP = 67.25


def face_signature(faces):
    order = np.lexsort((faces[:,:,2],faces[:,:,1],faces[:,:,0]),axis=1)
    return np.take_along_axis(faces,order[:,:,None],axis=1).reshape(-1,9)


def outside_cap(triangles):
    return triangles[~np.all(abs(triangles[:,:,1]-CAP)<.00001,axis=1)]


def verify_replacement(old, new, well, *, collider):
    old_exterior = outside_cap(old)
    new_plan = shapely.polygons(new[:,:, [0,2]])
    old_plan = shapely.polygons(old[:,:, [0,2]])
    old_footprint = shapely.union_all(old_plan[shapely.area(old_plan)>1e-8])
    new_footprint = shapely.union_all(new_plan[shapely.area(new_plan)>1e-8])
    if new_footprint.symmetric_difference(old_footprint).area > 0.001:
        raise ValueError('Recessed Birge roof changed its existing plan outline')
    # Retain every original wall, foundation and non-cap roof triangle.
    distances, _ = cKDTree(face_signature(new)).query(face_signature(old_exterior),p=np.inf)
    if len(distances) and distances.max()>.00001:
        raise ValueError('The archived Birge candidate differs from the existing walls or roof outside the cap')
    new_cap = new_plan[np.all(abs(new[:,:,1]-CAP)<.00001,axis=1)]
    if shapely.union_all(new_cap).intersection(well).area>.0001:
        raise ValueError('The original cap still hides the roof well')
    if collider:
        vertices = new.reshape(-1,3)
        merged = trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
        merged.merge_vertices(digits_vertex=5)
        if not merged.is_volume:
            raise ValueError('The Birge collision cap does not close its original eaves')


def replay_birge_roof(place, manifest):
    place = Path(place)
    evidence = json.loads((HERE/'review.json').read_text())
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(origin,evidence['transform']['origin_absolute_m']):
        raise ValueError('The archived Birge roof has a different coordinate frame')
    well = shapely.Polygon(np.asarray(evidence['fit']['well_polygon_absolute_east_south_m'])-origin[[0,2]])
    conversion = place.with_name('conversion.json')
    prior_conversion = conversion.read_bytes()
    input_sha = checksum(place)
    tree = ET.parse(place)
    store = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(store)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    meta = json.loads(value.text)
    scale = meta['metersPerStud']
    if scale!=.28 or json.loads(prior_conversion)!={'place':place.name,**meta}:
        raise ValueError('The native Birge place and conversion record are out of sync')
    geometry = payload['Geometry']
    arrays = children_by_name(geometry)
    _,_,staged_geometry,staged_images,staged = preview_document('Birge roof',scale)
    replacements = {}
    for name, spec in evidence['replace_nodes'].items():
        entries=[row for row in meta['meshes'] if row['node']==name]
        if len(entries)!=1:
            raise ValueError(f'Expected one original Birge mesh at {name}')
        original=entries[0]
        if original['faces'] + 32 != spec['faces']:
            raise ValueError('The Birge roof is already applied or its host has changed')
        positions=geometry_columns(original,_native_blob(arrays[original['key']]))[0]
        old=(positions+original['center'])*scale
        new=trimesh.load_mesh(HERE/spec['file'],process=False)
        if len(new.faces)!=spec['faces']:
            raise ValueError('The archived Birge roof face count changed')
        collider = bool(original.get('collisionProxy'))
        verify_replacement(old,new.triangles,well,collider=collider)
        if not collider:
            new=metric_uv(new,'membrane_roof')
        pack_node(np.eye(4),new,{},np.zeros(3),scale,staged_geometry,staged_images,staged,name,None)
        patched=staged['meshes'][-1]
        if patched['node']!=name or patched['faces']!=len(new.faces):
            raise ValueError('Unexpected native subdivision of Birge roof')
        if original['maps']!=patched['maps']:
            raise ValueError('The Birge roof no longer uses its original material maps')
        blob=_native_blob(children_by_name(staged_geometry)[patched['key']])
        info={**original, **{field:patched[field] for field in ('center','counts','faces')}}
        _verify_mesh(info,blob,meta)
        serialized=(geometry_columns(info,blob)[0]+info['center'])*scale
        np.testing.assert_allclose(serialized,new.triangles,atol=.00001,rtol=0)
        verify_replacement(old,serialized,well,collider=collider)
        replacements[name]=(original,info,blob)
    for name,(old,new,blob) in replacements.items():
        geometry.remove(arrays[old['key']])
        put_bytes(geometry,old['key'],blob)
        meta['meshes'][meta['meshes'].index(old)]=new
    meta['triangles']=sum(row['faces'] for row in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior_conversion)
    return dict(feature='w24024501',input_place_sha256=input_sha,place_sha256=digest,
                mesh_triangles={name:staged['faces'] for name,(_,staged,_) in replacements.items()},
                roof_well_area_m2=well.area,holdout_2018=evidence['holdout_2018'],
                limitation='Rooftop equipment represented by one measured aggregate mass.')


def finish_birge_roof(place):
    """Put ceramic tile on the observed perimeter and membrane inside the well."""
    place = Path(place)
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    meta = json.loads(value.text)
    if json.loads(prior) != {'place':place.name,**meta} or meta['metersPerStud'] != .28:
        raise ValueError('Birge roof material requires a synchronized native campus place')
    name = HOST+'-roof-finish'
    old, = [row for row in meta['meshes'] if row['node']==name]
    if old['faces']!=41:
        raise ValueError('Install the fitted Birge roof before its material split')
    geometry, images = payload['Geometry'], payload['Images']
    arrays = children_by_name(geometry)
    tris = (geometry_columns(old,_native_blob(arrays[old['key']]))[0]+old['center'])*.28
    perimeter = (abs(tris[:,:,1]-CAP)<.00001).all(axis=1)
    _,_,parts,maps,staged=preview_document('Birge measured roof materials',.28)
    roles = (('clay_tile',perimeter),('membrane_roof',~perimeter))
    for role,mask in roles:
        vertices=tris[mask].reshape(-1,3)
        model=trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
        asset=metric_uv(model,role)
        pack_node(np.eye(4),asset,{},np.zeros(3),.28,parts,maps,staged,f'{HOST}_{role}-roof-finish',None)
    for key,item in children_by_name(maps).items():
        if key not in meta['images']:
            images.append(item)
            meta['images'][key]=staged['images'][key]
    source = checksum(place)
    additions = {}
    for (role,mask), row in zip(roles,staged['meshes'],strict=True):
        blob=_native_blob(children_by_name(parts)[row['key']])
        _verify_mesh(row,blob,meta)
        decoded=(geometry_columns(row,blob)[0]+row['center'])*.28
        np.testing.assert_allclose(decoded,tris[mask],atol=.00001,rtol=0)
        key=row['node']+'-1'
        if key in arrays:
            raise ValueError('The Birge roof material already exists')
        put_bytes(geometry,key,blob)
        additions[row['node']]={**row,'key':key,'walkable':False}
    geometry.remove(arrays[old['key']])
    meta['meshes'].remove(old)
    meta['meshes'].extend(additions.values())
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    return {'feature':'w24024501','input_place_sha256':source,'place_sha256':digest,
            'mesh_triangles':{name:row['faces'] for name,row in additions.items()},
            'sources':{'ceramic_tile':'https://digicoll.lib.berkeley.edu/record/265181/files/berkeley_space_plan_v2_2.pdf#page=29',
                       'roof_color_context':'May 2022 NAIP four-band aerial imagery'},
            'limits':'Material split follows the fitted cap and well. Fine material boundaries inside the well are inferred.'}
