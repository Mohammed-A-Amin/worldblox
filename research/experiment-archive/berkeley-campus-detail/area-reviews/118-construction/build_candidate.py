"""Rebuild the Lower Sproul entrance in one scoped native XML edit."""
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from inspect_host import BASE, EAST, ORIGIN, SOUTH, heights, local, read_triangles
from merge_checked_native import (
    additions, apply_layout, field, group_bytes, index_layout, layout, open_mapping,
    packed_group, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
CANDIDATE = OUT / 'Chavez Lower Sproul Entrance.rbxlx'
FEATURE = 'w24025426'
HOST = f'r04_c04_{FEATURE}_0_0_0_building'
NODE = f'r04_c04_{FEATURE}_0_1_0_mapped_doors'
STOCK = f'facade-{FEATURE}-0-38-0-0'
SCALE = .28
REAR, FRONT = -.10, .105
PHOTO_ROOT = 'https://odac.berkeley.edu/sites/default/files/buildings-1_0/buildings-1/'
FRAME = (44, 49, 52, 255)
GLAZING = (49, 58, 58, 255)
HARDWARE = (146, 152, 150, 255)
DOOR_FRAME = (35, 41, 43, 255)


def enclosure(door, ground):
    threshold = float(door[..., 1].min())
    photo_door_height = 2.17  # Existing mapped head minus sill.
    door_head = threshold + photo_door_height
    sidelight_head = threshold + 2.47
    header_top = threshold + 2.90
    left, right = -2.07, 3.04
    pieces = []

    def block(x0, x1, y0, y1, z0, z1, color):
        lo, hi = np.array((x0,y0,z0)), np.array((x1,y1,z1))
        part = trimesh.creation.box(extents=hi-lo)
        part.apply_translation((hi+lo)/2)
        part.visual.vertex_colors = color
        pieces.append(part)

    def slab_at_grade(x0, x1):
        # The base slopes across the storefront. Underlap each short section.
        for start, end in zip(np.linspace(x0,x1,10)[:-1],np.linspace(x0,x1,10)[1:]):
            bottom = min(ground(x,z) for x in (start,end) for z in (REAR, .064))-.028
            block(start,end,bottom,threshold+.184,REAR,.064,FRAME)

    for x0, x1 in ((left,-.98),(.98,right)):
        slab_at_grade(x0,x1)
        block(x0,x1,threshold+.18,sidelight_head,REAR,.012,GLAZING)
        block(x0,x1,threshold+.74,threshold+.795,.012,.071,FRAME)
        block(x0,x1,sidelight_head-.069,sidelight_head,.012,.071,FRAME)

    for x in (left,-.98,.98,right-.06):
        block(x,x+.06,min(ground(x,.03)-.02,threshold+.12),sidelight_head,REAR,.075,FRAME)

    block(left,right,sidelight_head,header_top,REAR,.077,FRAME)
    block(-.98,1.04,door_head,sidelight_head,REAR,.075,FRAME)
    block(-.94,.94,threshold-.128,threshold+.009,REAR,.049,DOOR_FRAME)

    for x0,x1 in ((-.934,-.009),(.009,.934)):
        block(x0,x1,threshold,door_head,REAR,.012,GLAZING)
        block(x0,x1,threshold,threshold+.257,.012,.068,DOOR_FRAME)
        block(x0,x1,door_head-.063,door_head,.012,.068,DOOR_FRAME)
        for x in (x0,x1-.066):
            block(x,x+.066,threshold,door_head,.012,.068,DOOR_FRAME)
        block(x0+.085,x1-.07,threshold+1.03,threshold+1.071,.068,FRONT,HARDWARE)

    block(-.117,.117,door_head+.008,door_head+.058,.075,FRONT,DOOR_FRAME)

    result = trimesh.util.concatenate(pieces)
    points = result.vertices.copy()
    points[:,[0,2]] = ORIGIN + points[:,0,None]*EAST + points[:,2,None]*SOUTH
    result.vertices = points
    if not result.is_watertight or not result.is_winding_consistent:
        raise ValueError('Entrance solids are invalid')
    return result, threshold, len(pieces)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def identical_spans(base, candidate, edits):
    """Prove that untouched XML, geometry and routes stayed byte-identical."""
    old, new = 0, 0
    for start,end,insert in [*sorted(edits),(len(base),len(base),b'')]:
        length = start-old
        for offset in range(0,length,4<<20):
            count = min(length-offset,4<<20)
            if base[old+offset:old+offset+count] != candidate[new+offset:new+offset+count]:
                raise ValueError('Unexpected native payload change')
        new += length
        if candidate[new:new+len(insert)] != insert:
            raise ValueError('Unexpected replacement bytes')
        old,new = end,new+len(insert)
    if new != len(candidate):
        raise ValueError('Unexpected candidate length')


def build():
    with open_mapping(BASE) as base:
        start,end,meta = field(base,'manifest')
        baseline = deepcopy(meta)
        if meta['metersPerStud'] != SCALE or json.loads(BASE.with_name('conversion.json').read_text()) != {'place':BASE.name, **meta}:
            raise ValueError('Unexpected native root or scale')
        rows = {row['node']:row for row in meta['meshes'] if FEATURE in row['node']}
        existing = rows[NODE]
        door = local(read_triangles(base,existing))
        shell = local(read_triangles(base,rows[HOST+'-wall-finish']))
        zone = shell[(np.abs(shell[...,0].mean(1))<3.1) & (np.abs(shell[...,2].mean(1)+.08)<.006)]
        if len(zone)<30 or not np.allclose(door[...,0].min(),-.97,atol=.002):
            raise ValueError('Original wall or mapped door shifted')
        # Use only the packed terrain chunks close enough to meet the storefront.
        nearby = [r for r in meta['meshes'] if r['node']=='r04_c04_ground'
                  and np.linalg.norm(np.asarray(r['center'])[[0,2]]*SCALE-ORIGIN)<27]
        terrain = np.concatenate([local(read_triangles(base,r)) for r in nearby])

        def ground(x,z):
            elevations = heights(terrain,x,z)
            if len(elevations)==0:
                raise ValueError(f'No ground at {x}, {z}')
            return float(max(elevations))

        mesh,threshold,solids = enclosure(door,ground)
        sill_gap = threshold-ground(0,.049)
        if abs(sill_gap)>.012 or not REAR < -.08 < FRONT:
            raise ValueError('Failed door ground and wall contact')
        arrays = ET.Element('Geometry')
        extents = pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),
                            SCALE,arrays,ET.Element('Images'),meta,NODE,None)
        if len(extents)!=1 or not np.all(np.asarray(extents[0][0])>=np.asarray(meta['bounds'][0])) or not np.all(np.asarray(extents[0][1])<=np.asarray(meta['bounds'][1])):
            raise ValueError('Entrance mesh exceeded local packing limits')
        replacement = meta['meshes'].pop()
        replacement.update(key=existing['key'],walkable=False)
        arrays[0].find('Properties/string').text = existing['key']
        meta['meshes'][meta['meshes'].index(existing)] = replacement
        meta['triangles'] += replacement['faces']-existing['faces']
        original_layout = index_layout(layout(base))
        if original_layout[STOCK][1]['wall'] != f'{FEATURE}-0-38':
            raise ValueError('Unexpected competing stock sash')
        edits = [(start,end,serialized(meta)),
                 (*packed_group(base,'Geometry',existing['key']),ET.tostring(arrays[0],encoding='utf-8'))]
        edits += apply_layout(base,{STOCK:(original_layout[STOCK],None)})
        write_with_edits(base,CANDIDATE,edits)
        with open_mapping(CANDIDATE) as candidate:
            identical_spans(base,candidate,edits)
            patched = field(candidate,'manifest')[2]
            if patched!=meta:
                raise ValueError('Candidate manifest mismatch')
            delta = scoped_ids(original_layout,candidate,f'^{STOCK}$')
            _, others, images, applied = additions(deepcopy(baseline),baseline,patched,base,base,candidate,
                                                  {'nodes':f'^{NODE}$','key':'118'})
            if set(delta)!={STOCK} or others or images or len(applied)!=1:
                raise ValueError('Candidate is not scoped to the mapped entry and overlapping sash')
            decoded = read_triangles(candidate,replacement)
            error = float(np.max(np.abs(decoded-mesh.triangles)))
            if error>3e-5:
                raise ValueError('Vertex readback mismatch')
        collision_digest = sha256(group_bytes(base,'Geometry',rows['Collision-'+HOST]['key'])).hexdigest()
    candidate_sha256 = digest(CANDIDATE)
    receipt = {
        'status':'native_mesh_verified','feature_id':FEATURE,'base_path':str(BASE),
        'base_sha256':digest(BASE),'candidate_path':str(CANDIDATE),
        'candidate_sha256':candidate_sha256,'native_node':NODE,'affected_nodes':[NODE],
        'affected_recipe_keys':[STOCK],'retired_procedural_child_ids':[STOCK],
        'merge':{'key':'118','baseline':str(BASE),'patch':str(CANDIDATE),'nodes':f'^{NODE}$',
                 'placements':f'^{STOCK}$','patch_sha256':candidate_sha256,
                 'source_receipt':str(OUT/'receipt.json')},
        'sources':{
            'official_building_and_entry':'https://odac.berkeley.edu/wayfinding/campus-buildings/student-center',
            'lower_sproul_entry_photo':PHOTO_ROOT+'Cesar-Chavez-Entrance.jpg',
            'lower_sproul_overview_photo':PHOTO_ROOT+'Cesar-Chavez-Building-1.jpg',
            'mapped_host':'https://www.openstreetmap.org/way/24025426',
            'packed_geometry':'Verified v14 wall finish, mapped doors and r04_c04 terrain triangles',
        },
        'observations':{
            'entry':'Two dark framed glazed leaves, metallic push rails, central operator, expansive sidelights with low horizontal rails, and a dark continuous upper header.',
            'assembly_width_m':5.11,'assembly_height_above_threshold_m':2.90,
            'door_head_height_above_threshold_m':2.17,'mesh_faces':len(mesh.faces),'closed_solids':solids,
            'entry_origin_assembled_east_south_m':ORIGIN.tolist(),
        },
        'physical_contact':{
            'wall_plane_local_south_m':-.08,'rear_overlap_m':.02,'max_relief_from_wall_m':.185,
            'sill_assembled_y_m':threshold,'sill_center_minus_terrain_m':sill_gap,
            'sidelight_bases':'Short base sections overlap packed terrain; heights sampled at each section end.',
            'host_collision_group_sha256':collision_digest,'mesh_walkable':False,
        },
        'verification':{
            'max_vertex_roundtrip_error_m':error,'unmodified_xml_spans_byte_equal':True,
            'merge_scope_validated':True,'base_and_candidate_manifests_checked':True,
        },
        'held_details':[
            'Overhead concrete and name lettering, mural relief, exterior opener post and approach hardware require independent placement or surface evidence.',
            'Window and header extents are photo-ratio estimates constrained by the mapped wall and grade. Glazing is represented with opaque colored geometry.',
            'Native payload was checked offline. Studio rendering and traversal were not run.',
        ],
    }
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    build()
