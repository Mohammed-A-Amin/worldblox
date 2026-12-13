"""Fit the open west roof plaza and stair over the documented underground laboratory."""
import argparse
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.ops import unary_union
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from fit_remaining_roofs import buffer_at
from merge_checked_native import (
    apply_layout, field, folder_body, index_layout, layout, open_mapping,
    packed_group, serialized, write_with_edits,
)
from native_chemistry_west_deck import GRADE, ORIGIN, SCALE, grade, local_walkable, volume
from native_doe_north_portico import _verify_mesh
from probe import OUTDIR, prepare
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

LAB = 'r02_c06_w24025036_0_0_0_building'
COLLISION = 'Collision-' + LAB
PREFIX = 'r02_c06_chemistry_v17_'
SOURCES = [
    'https://www.berkeley.edu/map/giauque-hall/',
    'https://chemistry.berkeley.edu/node/1963',
    'https://digicoll.lib.berkeley.edu/record/265179/files/berkeley_space_plan_v1.pdf#page=66',
    'https://www.openstreetmap.org/way/1248812995',
    'https://www.openstreetmap.org/way/430889514',
]


def triangle_mesh(positions, process=False):
    vertices = positions.reshape(-1,3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1,3), process=process)


def decode(row, blob):
    result = [col.copy() for col in geometry_columns(row, blob)]
    result[0] = (result[0].astype(float)+row['center'])*SCALE + ORIGIN
    return result


def clip_roof(row, old, opening):
    original = old[0][:,:,[0,2]]
    projections = shapely.polygons(original)
    touched = np.asarray(shapely.intersects(projections,opening))
    if not touched.any():
        raise ValueError('Measured route does not intersect the laboratory roof.')
    result = [[col[~touched]] for col in old]
    for i in np.flatnonzero(touched):
        exterior = projections[i].difference(opening)
        if exterior.is_empty or exterior.area<1e-8:
            continue
        patches = [p for p in shapely.get_parts(exterior) if p.geom_type=='Polygon' and p.area>1e-8]
        for part in patches:
            triangles = shapely.orient_polygons(
                shapely.get_parts(shapely.constrained_delaunay_triangles(part)),exterior_cw=True)
            xz = np.asarray([np.asarray(poly.exterior.coords)[:3] for poly in triangles if poly.area>1e-8])
            if not xz.size:
                continue
            a,b,c = original[i]
            bas = np.linalg.solve(np.stack((b-a,c-a),axis=-1),(xz-a).reshape(-1,2).T).T
            weights = np.column_stack((1-bas.sum(axis=1),bas)).reshape(*xz.shape[:2],3)
            for output,col in zip(result,old,strict=True):
                output.append(weights @ col[i])
    columns = [np.concatenate(array) for array in result]
    columns[0] = (columns[0]-ORIGIN)/SCALE-row['center']
    normal = columns[1]
    normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-9)
    formats = ('<f4','<f4','<f4','u1')
    return pack_corners(list(zip(columns,formats))), int(touched.sum())


def pack_shapes(parts, origin):
    _,_,geometry,_,manifest = preview_document('Chemistry roof plaza',SCALE)
    for name,(mesh,walkable,hidden) in parts.items():
        visual = {'vertex_colors':mesh.visual.vertex_colors} if mesh.visual.kind=='vertex' else {}
        pack_node(np.eye(4),mesh,visual,-origin,SCALE,geometry,ET.Element('textures'),
                  manifest,name,None)
    arrays = children_by_name(geometry)
    packed = {}
    from native_chemistry_west_deck import _native_blob
    for row in manifest['meshes']:
        mesh,walkable,hidden = parts[row['node']]
        row = {**row,'key':f"chemistry-route-{row['node']}-{row['chunk']}",'walkable':walkable}
        if hidden:
            row['collisionProxy'] = True
        item = arrays.get(row['key'])
        # Staging keys are generated from the original preview manifest.
        source_entry = next(x for x in manifest['meshes']
                            if x['node']==row['node'] and x['chunk']==row['chunk'])
        packed[row['key']] = (row,_native_blob(arrays[source_entry['key']]))
    return packed


def render_geometry(stage, output, proof):
    place=once(stage)
    active=read(stage/'Rebuilt/geometry/manifest.json')
    if not np.array_equal(active['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Chemistry Plaza assembly origins disagree.')
    pieces, shapes, deck, route = prepare()
    walk_parts=[shape for shape,walkable in pieces.values() if walkable]
    walker=trimesh.util.concatenate(walk_parts)
    # Keep the buried laboratory volume except for the route and supported deck surface.
    # Preserve every other building without modifying its collider.
    corridor=unary_union([shape for name,(shape,y) in shapes.items() if name!='elevated_paving'])
    cuts=[]
    upper_opening = deck.intersection(route.buffer(3.1)).union(corridor).buffer(.04)
    for name,(shape,y) in shapes.items():
        selected = shape.intersection(route.buffer(3.1)) if name=='elevated_paving' else shape
        if selected.area > .001:
            cuts.append(volume(selected.buffer(.04),114,114-y+.035,'stone'))
    cut = trimesh.boolean.union(cuts,engine='manifold')
    with open_mapping(place) as source:
        start,end,meta=field(source,'manifest')
        index={row['node']:row for row in meta['meshes'] if row['node'] in
               (COLLISION,LAB+'-roof-finish',LAB+'-wall-finish')}
        room=triangle_mesh(decode(index[COLLISION],buffer_at(source,index[COLLISION]['key']))[0], process=True)
        if not room.is_volume or not cut.is_volume:
            raise ValueError('The Giauque collision operation requires closed volume inputs.')
        remaining=trimesh.boolean.difference([room,cut],engine='manifold')
        if not remaining.is_volume or remaining.volume > room.volume:
            raise ValueError('The underground collision volume did not close after routing.')
        original_roof=index[LAB+'-roof-finish']
        (new_roof,counts),touched=clip_roof(original_roof,
                                         decode(original_roof,buffer_at(source,original_roof['key'])),upper_opening)
        width = len(counts)
        size = sum(x*y for x,y in zip(counts,(12,12,8,4)))
        repl_roof={**original_roof,'counts':counts,'faces':(len(new_roof)-size)//(width*6)}
        if repl_roof['faces']<=0:
            raise ValueError('Route clipping emptied unscoped laboratory roof geometry.')
        all_parts={PREFIX+key:(mesh,walkable,False) for key,(mesh,walkable) in pieces.items()}
        all_parts[COLLISION]=(remaining,True,True)
        packed=pack_shapes(all_parts,ORIGIN)
        room_parts=[item for item in packed.values() if item[0]['node']==COLLISION]
        if len(room_parts)!=1:
            raise ValueError('Native Giauque volume should remain one chunk.')
        new_room,new_room_blob=room_parts[0]
        del packed[new_room['key']]
        new_room['key']=index[COLLISION]['key']
        replacements = {new_room['key']:(new_room,new_room_blob),repl_roof['key']:(repl_roof,new_roof)}
        for row,blob in [*packed.values(),*replacements.values()]:
            _verify_mesh(row,blob,meta)

        # Check the two flight surfaces, packed stairs and bounded clearance.
        import xml.etree.ElementTree as ET
        tree=ET.parse(place)
        storage=children_by_name(tree.getroot())['ReplicatedStorage']
        workspace=children_by_name(children_by_name(storage)['WorldbloxPreview'])
        old=local_walkable(meta,children_by_name(workspace['Geometry']))
        walking = [decode(row,blob)[0] for row,blob in packed.values() if row['walkable']]
        path_mesh=triangle_mesh(np.concatenate(walking))
        report=grade(path_mesh, old, deck, route)
        probes=np.array([route.interpolate(s).coords[0] for s in np.linspace(0,route.length,230)])
        profiles=mesh_heights(path_mesh,probes)
        cooked=triangle_mesh(decode(new_room,new_room_blob)[0],process=True)
        remaining_roof=triangle_mesh(decode(repl_roof,new_roof)[0])
        candidates=[cooked,remaining_roof]
        candidates.append(triangle_mesh(decode(index[LAB+'-wall-finish'],
                                              buffer_at(source,index[LAB+'-wall-finish']['key']))[0]))
        if not cooked.is_volume or not np.isfinite(profiles).all():
            raise ValueError('The packed terrace or the routed collider is invalid.')
        overhead = []
        for item in candidates:
            xyz=np.c_[probes[:,0],profiles+.04,probes[:,1]]
            directions=np.tile((0.,1.,0.),(len(xyz),1))
            _,indices,loc = item.ray.intersects_id(xyz,directions,return_locations=True)
            visible=(loc[:,1]-profiles[indices])<1.80 if len(loc) else np.array([],bool)
            overhead.extend(indices[visible].tolist())
        if overhead:
            raise ValueError(f'Corrected Giauque roof or collider still obstructs {len(set(overhead))} route stations.')
        room_contains=cooked.contains(np.c_[probes[:,0],profiles+.07,probes[:,1]])
        if room_contains.any():
            raise ValueError('The packed stair still enters the underground collision volume.')
        modifications=[]
        for key,(row,blob) in replacements.items():
            holder=ET.Element('root'); put_bytes(holder,key,blob)
            a,b=packed_group(source,'Geometry',key)
            modifications.append((a,b,ET.tostring(holder[0])))
        added = ET.Element('root')
        for key,(row,blob) in packed.items():
            put_bytes(added,key,blob)
        offset=folder_body(source,'Geometry')
        modifications.append((offset,offset,b''.join(ET.tostring(e) for e in added)))
        meta['meshes']=[replacements[r['key']][0] if r['key'] in replacements else r for r in meta['meshes']]
        meta['meshes'].extend(row for row,_ in packed.values())
        meta['triangles']=sum(row['faces'] for row in meta['meshes'])
        modifications.append((start,end,serialized(meta)))
        # Remove only procedural basement ornaments whose anchors are within the cleared route.
        layout_rows=index_layout(layout(source))
        candidates={'facade','trim','cornice'}
        cleared={}
        for ident,pair in layout_rows.items():
            if ident.split('-')[0] not in candidates or 'w24025036' not in ident:
                continue
            location=np.array(pair[1]['xyz'])+ORIGIN
            if upper_opening.covers(shapely.Point(location[[0,2]])):
                y=mesh_heights(path_mesh,location[[0,2]][None])[0]
                if np.isfinite(y) and y-.15 <= location[1] <= y+2.4:
                    cleared[ident]=(pair,None)
        modifications.extend(apply_layout(source,cleared))
        write_with_edits(source,output,modifications)
    with open_mapping(output) as checked:
        if field(checked,'manifest')[2]!=meta:
            raise ValueError('Generated plaza metadata failed to reopen.')
        for key,(_,blob) in {**replacements,**packed}.items():
            if buffer_at(checked,key)!=blob:
                raise ValueError(f'Published roof-plaza bytes changed for {key}.')
    write_json(proof,{'source':str(place),'source_sha256':checksum(place),'output':str(output),
                      'place_sha256':checksum(output),'nodes':[x[0]['node'] for x in [*replacements.values(),*packed.values()]],
                      'retired_facade_layout_ids':sorted(cleared),'grade':report,
                      'measured_open_route_stations':len(probes),'roof_faces_intersecting_cleared_route':touched,
                      'scope':'Restored west rooftop plaza and southern outdoor stairs. Cleared the documented mostly underground lab shell only where modeled walking surfaces require headroom.',
                      'limitations':'The west plaza uses a surveyed representative slab elevation. Tread edges, slab depth and planter colors are inferred. Other Chemistry Plaza entrances and its full eastern terrace are outside this patch.',
                      'sources':SOURCES})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('receipt',type=Path)
    args=parser.parse_args()
    render_geometry(args.source,args.output,args.receipt)
