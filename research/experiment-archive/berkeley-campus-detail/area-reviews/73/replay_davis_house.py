"""Install the five photographed Davis House openings in a packed campus copy."""
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _placement_edits, _publish, _value, _verify_mesh
from read_host import feature, load_scoped, local, origin, triangle_mesh, start, along, outward
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

WALL = f'{feature}-0-6'
HOST = f'r04_c10_{feature}_0_0_0_building-wall-finish'
STOCK = {f'facade-{WALL}-{bay}-{floor}' for bay in range(5) for floor in range(3)}


def replay(place, manifest):
    place = Path(place)
    conversion = place.with_name('conversion.json')
    original = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    meta_value = _value(payload['manifest'])
    meta = json.loads(meta_value.text)
    scale = meta['metersPerStud']
    if (scale != .28 or not np.array_equal(manifest['assembled_origin_east_up_south_m'], origin)
            or json.loads(original) != {'place': place.name, **meta}):
        raise ValueError('Davis House facade requires its original Berkeley frame and native sidecar')
    geometry, images = payload['Geometry'], payload['Images']
    arrays = children_by_name(geometry)
    by_name = {row['node']: row for row in meta['meshes']}
    pieces = load_scoped()
    if pieces.keys() & by_name.keys():
        raise ValueError('Davis House facade already exists')

    recipes = [json.loads(_value(payload['LocalFacadePlacements']).text)['modules']]
    if 'FacadeBatches' in payload:
        recipes.extend(json.loads(_value(batch).text) for batch in children_by_name(payload['FacadeBatches']).values())
    old_stock = {row['id']:row for rows in recipes for row in rows if row['id'] in STOCK}
    if old_stock.keys() != STOCK or any(row['wall'] != WALL or row['kit'] != 'Inset-Sash' for row in old_stock.values()):
        raise ValueError('Davis House original front window recipe changed')
    def decode(name):
        row = by_name[name]
        return (geometry_columns(row, _native_blob(arrays[row['key']]))[0]+row['center'])*scale

    fitted = triangle_mesh(np.concatenate([local(mesh.triangles) for mesh in pieces.values()]))
    triangles = shapely.polygons(fitted.triangles[:, :, [0, 2]])
    facade = shapely.union_all(triangles[shapely.area(triangles) > 1e-9])
    missing = []
    for row in old_stock.values():
        station, _, elevation = local(np.asarray(row['xyz']))
        width = row.get('widthScale', 1.) * .625
        height = row.get('heightScale', 1.)
        mouth = shapely.box(station-width, elevation-.84*height, station+width, elevation+.82*height)
        uncovered = mouth.difference(facade)
        if uncovered.area > .0001:
            missing.append(uncovered.buffer(.004))
    closure = None
    if missing:
        plan = shapely.union_all(missing)
        if plan.area > 1.4:
            raise ValueError('The archival facade would need wider repairs to legacy openings')
        triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(plan))
        patch = np.asarray([p.exterior.coords[:3] for p in triangles]).reshape(-1,2)
        xz = start + patch[:,0,None]*along + .004*outward
        closure = triangle_mesh(np.c_[xz[:,0], patch[:,1]-origin[1], xz[:,1]])
        reversed_faces = (closure.face_normals[:,[0,2]]@outward) < 0
        closure.faces[reversed_faces] = closure.faces[reversed_faces,::-1]
        host_row = by_name[HOST]
        reference = geometry_columns(host_row, _native_blob(arrays[host_row['key']]))
        host_plane = local((reference[0]+host_row['center'])*scale)
        front = (abs(host_plane[:,:,1]).max(axis=1) < .002) & ((reference[1][...,[0,2]]@outward).min(axis=1) > .98)
        samples = host_plane[front][:,:,[0,2]].reshape(-1,2)
        uv_fit, *_ = np.linalg.lstsq(np.c_[samples, np.ones(len(samples))], reference[2][front].reshape(-1,2), rcond=None)
        uv = np.c_[patch, np.ones(len(patch))]@uv_fit
        uv[:,1] = 1-uv[:,1]
        closure.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial())
        pieces['r04_c10_davis_house_wall_closure'] = closure
    host = triangle_mesh(local(decode(HOST)))
    evidence = json.loads(Path('research/transfer/walking-facades/opening-readback.json').read_bytes())
    probes = np.array([p['location'] for p in evidence])
    old_depth = mesh_heights(host, probes)
    planned = mesh_heights(fitted, probes)
    if not np.isfinite(planned).all() or not (planned > old_depth + .01).all():
        raise ValueError('Native wall occludes part of the registered Davis House facade')
    edits = _placement_edits(payload, old_stock)

    _, _, staged_geometry, staged_images, staged = preview_document('Davis House facade', scale)
    for name, mesh in pieces.items():
        authored = {'vertex_colors':mesh.visual.vertex_colors} if mesh.visual.kind=='vertex' else {}
        pack_node(np.eye(4), mesh, authored, np.zeros(3), scale, staged_geometry, staged_images, staged, name, None)
    for row in staged['meshes']:
        if row['node'] == 'r04_c10_davis_house_wall_closure':
            row.update(maps=by_name[HOST]['maps'], doubleSided=True)
    needed = {key for row in staged['meshes'] for key in row['maps'].values()}
    for key, item in children_by_name(staged_images).items():
        if key in needed and key not in meta['images']:
            images.append(item)
            meta['images'][key] = staged['images'][key]
    new_meshes = []
    staged_arrays = children_by_name(staged_geometry)
    depths = []
    for row in staged['meshes']:
        key = f'{row["node"]}-{row["chunk"]}'
        if key in arrays:
            raise ValueError('Davis House data key already exists')
        blob = _native_blob(staged_arrays[row['key']])
        _verify_mesh(row, blob, meta)
        back = (geometry_columns(row, blob)[0]+row['center'])*scale
        depths.append(local(back))
        put_bytes(geometry, key, blob)
        meta['meshes'].append({**row, 'key':key, 'walkable':False})
        new_meshes.append(row['faces'])
    actual = mesh_heights(triangle_mesh(np.concatenate(depths)), probes)
    error = np.max(abs(actual-planned))
    if not np.isfinite(error) or error > .00003:
        raise ValueError('The packed Davis House openings differ from their source geometry')
    for value, data in edits:
        value.text = json.dumps(data, separators=(',', ':'), allow_nan=False)
    meta['triangles'] = sum(row['faces'] for row in meta['meshes'])
    meta_value.text = json.dumps(meta, separators=(',', ':'), allow_nan=False)
    digest = _publish(place, tree, meta, conversion, original)
    return {'feature':feature,'place_sha256':digest,'new_triangles':sum(new_meshes),
            'openings':len({p['opening'] for p in evidence}), 'opening_mesh_probes':len(actual),
            'maximum_serialization_error_m':float(error),'retired_modules':sorted(STOCK), 'closed_legacy_cut_area_m2':float(plan.area if missing else 0.),
            'source':'build/campus-photo-masonry/tiles/r04_c10.glb',
            'fit_evidence':'research/transfer/walking-facades/davis-photo-fit.json'}
