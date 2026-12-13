"""Pack the photo-identified Hertz Hall gable, west wings and south window groups."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from hertz_shell import HERE, FEATURE, HOST, PROXY, ROOF, V, boundary_edges, local_xy, score, triangle_plan, volume
from native_doe_north_portico import _native_blob, _placement_edits, _publish, _value, _verify_mesh
from roof_tones import package
from surveyed_crossings import checksum
from worldblox.architectural_materials import metric_uv
from worldblox.export import write_json
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document


WINDOWS = [(1.91, 3.96, 2), (4.84, 8.98, 4), (9.79, 11.75, 2)]
WINDOW_BOTTOM, WINDOW_TOP = 104.10, 109.36
TILE = 'r03_c06'
ROW_COUNT = 6
WALL = HOST + '-wall-finish'


def vertical_face(corners, poly):
    pieces = []
    for face in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
        uv = np.asarray(face.exterior.coords)[:3]
        xyz = corners[0] + uv[:,0,None] * (corners[1]-corners[0])
        xyz[:,1] = uv[:,1]
        pieces.append(xyz)
    return pieces


def side_faces(roofs, floor, south_z):
    triangles = []
    opening_area = 0.
    for roof in roofs:
        for i, j in boundary_edges(roof):
            a, b = roof.vertices[[i,j]]
            pa,pb = local_xy(np.array([a[[0,2]],b[[0,2]]]))
            surface = Polygon([(0,floor),(1,floor),(1,b[1]),(0,a[1])])
            if min(pa[1],pb[1]) >= south_z:
                for start, end, _ in WINDOWS:
                    first, last = sorted((np.array([start,end])-pa[0])/(pb[0]-pa[0]))
                    opening = box(first, WINDOW_BOTTOM, last, WINDOW_TOP)
                    opening_area += surface.intersection(opening).area * abs(pb[0]-pa[0])
                    surface = surface.difference(opening)
            triangles.extend(vertical_face((a,b),surface))
    if abs(opening_area - sum((b-a)*(WINDOW_TOP-WINDOW_BOTTOM) for a,b,_ in WINDOWS)) > .02:
        raise ValueError(f'Hertz south window cutouts drifted in its measured end wall: {opening_area}')
    vertices = np.asarray(triangles).reshape(-1,3)
    return trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)


def glazed_wall(roof):
    local = local_xy(roof.vertices[:,[0,2]])
    southern = sorted(local[local[:,1] > 24.25], key=lambda row:row[0])
    first, end = southern[0], southern[-1]
    a, b = roof.vertices[min(range(len(local)),key=lambda i:np.linalg.norm(local[i]-first))], roof.vertices[
        min(range(len(local)),key=lambda i:np.linalg.norm(local[i]-end))]
    direction = (b-a)/(end[0]-first[0])
    pieces = []

    def plate(start,end,height0,height1,depth0,depth1,rgb):
        verts=[]
        for offset in (depth0,depth1):
            for u, y in ((start,height0),(end,height0),(end,height1),(start,height1)):
                v = a + (u-first[0])*direction
                v[[0,2]] += offset*V
                v[1] = y
                verts.append(v)
        face=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                       [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]])
        part=trimesh.Trimesh(verts,face,process=False)
        part.visual.vertex_colors = [*rgb,255]
        pieces.append(part)

    for left,right,columns in WINDOWS:
        plate(left,right,WINDOW_BOTTOM,WINDOW_TOP,-.155,-.129,(37,50,51))
        plate(left-.025,left+.098,WINDOW_BOTTOM,WINDOW_TOP,-.14,.021,(167,159,138))
        plate(right-.098,right+.025,WINDOW_BOTTOM,WINDOW_TOP,-.14,.021,(167,159,138))
        plate(left,right,WINDOW_BOTTOM-.026,WINDOW_BOTTOM+.095,-.14,.045,(196,182,154))
        plate(left,right,WINDOW_TOP-.098,WINDOW_TOP+.025,-.14,.021,(181,171,150))
        for u in np.linspace(left,right,columns+1)[1:-1]:
            plate(u-.036,u+.036,WINDOW_BOTTOM+.095,WINDOW_TOP-.095,-.14,-.041,(165,159,142))
        for y in np.linspace(WINDOW_BOTTOM,WINDOW_TOP,ROW_COUNT+1)[1:-1]:
            plate(left+.095,right-.095,y-.031,y+.031,-.14,-.041,(165,159,142))
    result=trimesh.util.concatenate(pieces)
    assert result.visual.kind == 'vertex'
    return result


def apply(build):
    place=once(build)
    sidecar=place.with_name('conversion.json')
    prior=sidecar.read_bytes()
    source=checksum(place)
    evidence=read(HERE/'hertz-measured-evidence.json')
    asset=HERE/'hertz-measured-roof.npz'
    if checksum(asset)!=evidence['bundle_sha256']:
        raise ValueError('Hertz measured geometry asset changed')
    manifest=read(build/'Rebuilt/geometry/manifest.json')
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    tree, payload, value, meta=package(place)
    if (json.loads(prior)!={'place':place.name,**meta} or meta['metersPerStud']!=.28
            or not np.array_equal(origin,evidence['origin'])):
        raise ValueError('Hertz Hall needs verified source geography and native scale')
    existing=children_by_name(payload['Geometry'])
    by_node={row['node']:row for row in meta['meshes'] if row['node'] in evidence['old_buffers']}
    if set(by_node)!=set(evidence['old_buffers']):
        raise ValueError('Hertz source wall, roof or collision is missing')
    for node,row in by_node.items():
        if evidence['old_buffers'][node] != {'faces':row['faces'], 'sha256':sha256(_native_blob(existing[row['key']])).hexdigest()}:
            raise ValueError(f'Hertz source buffer differs at {node}')
    groups=[json.loads(_value(payload['LocalFacadePlacements']).text)['modules']]
    groups.extend(json.loads(_value(item).text) for item in children_by_name(payload['FacadeBatches']).values())
    frozen={row['id']:row for group in groups for row in group if row.get('feature')==FEATURE}
    if len(frozen)!=213:
        raise ValueError('Hertz expected 213 superseded procedural facade placements')
    placement_edits = _placement_edits(payload, frozen)
    archive=np.load(asset)
    upper=trimesh.Trimesh(archive['upper_vertices'],archive['upper_faces'],process=False)
    lower=trimesh.Trimesh(archive['lower_vertices'],archive['lower_faces'],process=False)
    roof_pair=(upper,lower)
    floor=evidence['floor_m']
    walls=side_faces(roof_pair,floor,24.25)
    glazing=glazed_wall(upper)
    upper_tile=metric_uv(upper,'clay_tile',facade_detail=True)
    lower_tile=metric_uv(lower,'clay_tile',facade_detail=True)
    # Reuse the original architecturally identified tile and its 2022 RGB calibration.
    tile_maps=by_node[ROOF]['maps']
    names=[
        (HOST+'-gable-clay-tile',upper_tile,False,False),
        (HOST+'-low-wing-clay-tile',lower_tile,False,False),
        (HOST+'-surveyed-walls',metric_uv(walls,'stucco',facade_detail=True),False,False),
        (HOST+'-south-glazed-groups',glazing,False,True),
        ('Collision-'+HOST+'-gable',volume(upper,floor),True,False),
        ('Collision-'+HOST+'-wing',volume(lower,floor),True,False),
    ]
    updated=[]
    _,_,staged_geo,staged_images,staged=preview_document('Hertz Hall reconstructed exterior',.28)
    name_roles={name:(solid,color) for name,_,solid,color in names}
    for name,mesh,_,color in names:
        mesh.apply_translation(-origin)
        attributes={'vertex_colors':mesh.visual.vertex_colors} if color else {}
        pack_node(np.eye(4),mesh,attributes,np.zeros(3),.28,staged_geo,staged_images,staged,name,TILE)
    counts=Counter(row['node'] for row in staged['meshes'])
    if any(counts[name]!=1 for name,_,solid,_ in names if solid):
        raise ValueError('Hertz individual collision masses need one closed part each')
    staged_arrays=children_by_name(staged_geo)
    maps=children_by_name(staged_images)
    for key, dimensions in staged['images'].items():
        if key not in meta['images']:
            put_bytes(payload['Images'],key,_native_blob(maps[key]))
            meta['images'][key]=dimensions
    decoded={}
    for row in staged['meshes']:
        solid,_=name_roles[row['node']]
        key=f"hertz75-{row['node']}-{row['chunk']}"
        if key in existing:
            raise ValueError('Duplicate Hertz replay mesh key')
        attrs={**row,'key':key,'walkable':solid}
        if solid:
            attrs['collisionProxy']=True
        if row['node'].endswith('-clay-tile'):
            attrs['maps']=tile_maps
        blob=_native_blob(staged_arrays[row['key']])
        _verify_mesh(attrs,blob,meta)
        put_bytes(payload['Geometry'],key,blob)
        updated.append(attrs)
        faces=(geometry_columns(attrs,blob)[0].astype(float)+attrs['center'])*.28+origin
        mesh=trimesh.Trimesh(faces.reshape(-1,3),np.arange(faces.size//3).reshape(-1,3),process=True)
        decoded[attrs['node']]=mesh
        if solid:
            mesh.merge_vertices(digits_vertex=5)
            if not mesh.is_volume:
                raise ValueError(f'Packed Hertz proxy lost its solid boundary: {attrs["node"]}')
    # Recheck measured roofs in the same study without interpreting normals as height.
    reference = Path('.cache/return-roofs-campus/w24024671-reference.npy')
    if checksum(reference)!=evidence['reference_cells_sha256']:
        raise ValueError('The Hertz independent sample archive has changed')
    old_row=by_node[ROOF]
    old_xyz=(geometry_columns(old_row,_native_blob(existing[old_row['key']]))[0].astype(float)+old_row['center'])*.28+origin
    cells=np.load(reference)
    cells=cells[shapely.contains_xy(triangle_plan(old_xyz).buffer(-.20),*cells[:,:2].T)]
    packed_roof=score(cells[:,:2],cells[:,2]+.03150177001953125,
                      [decoded[HOST+'-gable-clay-tile'],decoded[HOST+'-low-wing-clay-tile']])
    if abs(packed_roof['mae_m']-evidence['independent_roof']['after']['mae_m']) > .00001:
        raise ValueError('Packed Hertz surface no longer passes its independent benchmark')
    removed = [by_node[node] for node in (ROOF,PROXY,WALL)]
    for row in removed:
        payload['Geometry'].remove(existing[row['key']])
    meta['meshes']=[row for row in meta['meshes'] if row not in removed]+updated
    meta['triangles']=sum(row['faces'] for row in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    for element, replacement in placement_edits:
        element.text=json.dumps(replacement,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,sidecar,prior)
    _, reopened, _, native=package(place)
    names_saved=children_by_name(reopened['Geometry'])
    if native!=meta or any(row['key'] not in names_saved for row in updated):
        raise ValueError('Hertz native place did not reopen with its packed mesh scope')
    return {**evidence,'input_place_sha256':source,'place_sha256':digest,'packed_held_out_roof':packed_roof,
            'replaced_native_modules':len(frozen),'south_glazing_groups':[[a,b,c] for a,b,c in WINDOWS],
            'window_rows_estimated':ROW_COUNT,'wall_reconstruction_limitation':
            'Visible south panes were modeled as recessed glazing from the two outdoor views. Proportions and hidden lower pane divisions are approximate. Other facades retain mapped door relief and rebuilt stucco massing.'}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('build',type=Path)
    cli.add_argument('receipt',type=Path)
    args=cli.parse_args()
    write_json(args.receipt,apply(args.build))
