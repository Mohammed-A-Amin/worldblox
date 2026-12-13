"""Fit the documented west stair tower glazing to Stern Hall wall 25."""
from hashlib import file_digest, sha256
import os
import re
import xml.etree.ElementTree as ET

from contact import inspect
from probe import b, d, geometry
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout,
    layout, open_mapping, scoped_ids, serialized, write_with_edits,
)
import numpy as np
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

FEATURE = 'w473599694'
NODE = 'r00_c07_w473599694_west_stair_tower_glazing'
CANDIDATE = d / 'stern-west-stair-tower-candidate.rbxlx'
REPORT = 'https://newspack-berkeleyside-cityside.s3.amazonaws.com/wp-content/uploads/2022/05/Report-on-Stern-Hall.pdf'


def build_glazing(anchor, along, out, plane, floor):
    left, right = plane[:, :, 0].min(), plane[:, :, 0].max()
    bottom, top = 74.58, 83.94
    stations = np.linspace(left + .04, right - .04, 5 + 1)
    rails = bottom + np.array([0., .25, .49, .73, .968]) * (top - bottom)
    frame = (118, 141, 147, 255)
    fascia = (64, 91, 84, 255)
    panes = [(57, 69, 67, 255), (75, 88, 88, 255),
             (91, 104, 106, 255), (112, 124, 127, 255)]
    pieces = []
    basis = np.array([[along[0], 0, out[0]], [0, 1, 0], [along[1], 0, out[1]]])

    def block(x0, x1, y0, y1, z0, z1, color, bed=None):
        lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        solid = trimesh.creation.box(extents=hi-lo)
        solid.apply_translation((hi+lo)/2)
        xyz = solid.vertices.copy()
        if bed is not None:
            lower = xyz[:, 1] < (y0+y1)/2
            xyz[lower, 1] = np.interp(xyz[lower, 0], [x0, x1], bed)
        solid.vertices = xyz @ basis.T + [anchor[0], 0, anchor[2]]
        solid.invert()
        solid.visual.vertex_colors = np.tile(color, (len(xyz), 1))
        pieces.append(solid)

    def grade(s, depth):
        return mesh_heights(floor, anchor[[0, 2]] + np.asarray(s)[:, None]*along + depth*out)

    edge = grade(stations[[0, -1]], .045)
    samples = grade(np.linspace(stations[0], stations[-1], 21), .045)
    if not np.all(np.isfinite(samples)):
        raise ValueError('West court surface is missing below the sill')
    buried = edge - .025
    if max(np.interp(np.linspace(0, 1, len(samples)), [0, 1], buried) - samples) >= 0:
        raise ValueError('Sill underside does not meet the court surface')
    block(stations[0], stations[-1], min(buried), bottom, -.09, .045, (97, 109, 108, 255), buried)
    for station in stations:
        block(station-.035, station+.035, bottom, rails[-1], -.077, .082, frame)
    for y in rails:
        block(left+.008, right-.008, y-.027, y+.027, -.074, .084, frame)
    block(left+.008, right-.008, rails[-1]+.027, top, -.08, .148, fascia)

    for i, (x0, x1) in enumerate(zip(stations[:-1], stations[1:])):
        for j, (y0, y1) in enumerate(zip(rails[:-1], rails[1:])):
            xlo, xhi = x0+.035, x1-.035
            if i == 4 and j == 0:  # Station increases toward the left in Figure 4.
                rail = y0 + .20
                split = y0 + .98
                block(xlo, xhi, y0+.027, rail, -.072, .104, frame)
                block(xlo, xhi, split-.024, split+.024, -.072, .108, frame)
                for a, z in [(xlo, xlo+.038), (xhi-.038, xhi)]:
                    block(a, z, rail, y1-.027, -.072, .104, frame)
                for a, z in [(rail, split-.024), (split+.024, y1-.027)]:
                    block(xlo+.038, xhi-.038, a, z, -.069, .032, panes[j])
            else:
                block(xlo, xhi, y0+.027, y1-.027, -.075, .019, panes[j])

    if not all(piece.is_volume for piece in pieces):
        raise ValueError('A glazing component is not an oriented closed solid')
    observations = {
        'assembled_wall_endpoints_east_south_m': [
            (anchor[[0,2]] + s*along - .056*out).tolist() for s in (left, right)
        ],
        'host_wall_width_m': float(right-left),
        'glazing_width_m': float(stations[-1]-stations[0]),
        'threshold_assembled_y_m': bottom,
        'top_assembled_y_m': top,
        'door_bay_width_m': float(stations[-1]-stations[-2]),
        'door_bay_height_m': float(rails[1]-rails[0]),
        'glazing_columns': 5,
        'glazing_rows': 4,
        'sill_top_above_court_at_21_samples_m': [float(bottom-samples.max()), float(bottom-samples.min())],
        'sill_minimum_burial_below_court_m': float(np.min(samples-np.linspace(*buried,len(samples)))),
        'maximum_exterior_relief_from_host_m': .204,
    }
    return trimesh.util.concatenate(pieces), observations


def check_wall(plane, observations):
    # Probe solid field at both sides of the former sash columns and at low level.
    stations = [-2.4, -1.5, 1.5, 2.4]
    probes = np.array([[s,y,.15] for s in stations for y in (74.8,76.,77.5,79.,82.,83.7)])
    shape = trimesh.Trimesh(plane.reshape(-1,3), np.arange(plane.size//3).reshape(-1,3), process=False)
    hits, indices, _ = shape.ray.intersects_location(probes, np.tile([0,0,-1],(len(probes),1)),
                                                      multiple_hits=False)
    if len(indices) != len(probes) or abs(hits[:,2]+.056).max() > .00001:
        raise ValueError('Stern glazing support plane failed contact probes')
    observations['wall_contact_probe_count'] = len(indices)
    observations['wall_contact_depth_relative_to_recipe_m'] = [float(hits[:,2].min()),float(hits[:,2].max())]


def compare_copy(source, candidate, edits):
    """Check every byte and hash both files in the same pass."""
    digests = sha256(), sha256()
    oldpos = newpos = 0
    stride = 4 << 20
    for start, end, replacement in sorted([*edits,(len(source),len(source),b'')]):
        for offset in range(oldpos, start, stride):
            original = source[offset:min(start,offset+stride)]
            index = newpos + offset - oldpos
            actual = candidate[index:index+len(original)]
            if actual != original:
                raise ValueError(f'Unrelated original bytes changed at {offset}')
            digests[0].update(original)
            digests[1].update(actual)
        newpos += start-oldpos
        if candidate[newpos:newpos+len(replacement)] != replacement:
            raise ValueError('A scoped edit did not round-trip')
        digests[0].update(source[start:end])
        digests[1].update(replacement)
        oldpos = end
        newpos += len(replacement)
    if newpos != len(candidate):
        raise ValueError('Candidate has unexpected trailing bytes')
    return tuple(h.hexdigest() for h in digests)


def main():
    if CANDIDATE.exists():
        raise FileExistsError(CANDIDATE)
    pending = CANDIDATE.with_suffix('.pending')
    try:
        with open_mapping(b) as source:
            original, host, local, along, out, anchor, plane, floor = inspect(source)
            if original['metersPerStud'] != .28 or len(local) != 6:
                raise ValueError('Expected v14 Stern wall 25 at native scale with six original recipe records')
            mesh, observations = build_glazing(anchor,along,out,plane,floor)
            check_wall(plane, observations)
            arrays, images = ET.Element('Geometry'), ET.Element('Images')
            revised = {**original,'meshes':original['meshes'][:]}
            extents = pack_node(np.eye(4), mesh, {'vertex_colors':mesh.visual.vertex_colors},
                                np.zeros(3), .28, arrays, images, revised, NODE, None)
            row = revised['meshes'][-1]
            row['walkable'] = False
            if len(extents)!=1 or len(arrays)!=1 or len(images):
                raise ValueError('Expected exactly one vertex-colored geometry chunk')
            if np.any(extents[0][0] < original['bounds'][0]) or np.any(extents[0][1] > original['bounds'][1]):
                raise ValueError('Stern reconstruction exceeded campus bounds')
            revised['triangles'] = sum(entry['faces'] for entry in revised['meshes'])
            if len({entry['key'] for entry in revised['meshes']})!=len(revised['meshes']):
                raise ValueError('Candidate geometry key collides')
            before = index_layout(layout(source))
            removed = {r['id']:(before[r['id']],None) for r in local}
            edits = apply_layout(source,removed)
            start,end,_ = field(source,'manifest')
            edits.append((start,end,serialized(revised)))
            pos = folder_body(source,'Geometry')
            edits.append((pos,pos,ET.tostring(arrays[0],encoding='utf-8')))
            write_with_edits(source,pending,edits)

            with open_mapping(pending) as candidate:
                base_sha,candidate_sha = compare_copy(source,candidate,edits)
                loaded = field(candidate,'manifest')[2]
                if loaded != revised:
                    raise ValueError('Candidate manifest readback differs')
                pattern = '^(?:'+'|'.join(re.escape(k) for k in sorted(removed))+')$'
                if scoped_ids(before,candidate,pattern) != removed:
                    raise ValueError('Unexpected candidate recipe changes')
                _, transfer_mesh, transfer_images, transfer_audit = additions(
                    {**original,'meshes':original['meshes'][:]},original,loaded,source,source,candidate,
                    {'nodes':'^'+re.escape(NODE)+'$','key':'125-stern'})
                if len(transfer_mesh)!=1 or transfer_images or len(transfer_audit)!=1:
                    raise ValueError('Parent merge cannot transfer the candidate as a single mesh')
                v, _, _, rgb = geometry(candidate,row)
                error = float(np.max(abs((v+row['center'])*.28-mesh.triangles)))
                if error > .00002 or not np.array_equal(rgb,mesh.visual.vertex_colors[mesh.faces]):
                    raise ValueError('Glazing triangles or finish colors changed during packing')
                collision = next(r for r in original['meshes'] if r['collisionProxy']
                                 and FEATURE in r['node'])
                collision_hash = sha256(group_bytes(candidate,'Geometry',collision['key'])).hexdigest()
        os.replace(pending,CANDIDATE)
    finally:
        pending.unlink(missing_ok=True)

    report = {
        'status':'verified_native_candidate',
        'feature_id':FEATURE,
        'wall_id':FEATURE+'-0-25',
        'base_path':str(b),
        'base_sha256':base_sha,
        'candidate_path':str(CANDIDATE),
        'candidate_sha256':candidate_sha,
        'affected_node_names':[NODE],
        'native_node':NODE,
        'native_mesh_key':row['key'],
        'faces':row['faces'],
        'affected_recipe_keys':sorted(removed),
        'retired_procedural_child_ids':sorted(removed),
        'mesh_scope_regex':'^'+re.escape(NODE)+'$',
        'placement_scope_regex':pattern,
        'sources':[
            {'url':REPORT+'#page=19','role':'Layout diagram and adjacent wing identity'},
            {'url':REPORT+'#page=30','role':'Figure 4 shows west stair tower, blue-gray five-column by four-row glazing, ground door at viewer left and green fascia'},
            {'url':REPORT+'#page=28','role':'Exterior material history documents painted board-form concrete and metal trim'},
            {'url':'https://www.berkeley.edu/wp-content/uploads/2024/04/sternHall.jpg',
             'local':'photo-reference/d9b7f870567d6956.jpg','role':'Separate columned facade, color context only'},
            {'local':'area-reviews/03/area-measurements.json','role':'Stern footprint identity and survey context'},
            {'local':str(b),'role':'Wall plane, full face width and native court elevations'},
        ],
        'geometric_observations':observations,
        'verification':{
            'scope':'All bytes outside the manifest value, one facade batch value, and one new geometry block compare equal. The manifest appends exactly one mesh and the recipe index removes exactly six target-wall placements.',
            'merge_transfer_probe':transfer_audit,
            'packed_max_triangle_vertex_error_m':error,
            'collision_proxy_node':collision['node'],
            'collision_proxy_packed_xml_sha256':collision_hash,
            'new_mesh_walkable':row['walkable'],
            'finish_colors_readback_exact':True,
        },
        'limitations':[
            'Station, width, and court contact are fitted to the v14 host. Glazing elevations, member sizes and finish colors are photo-based estimates.',
            'Glass is opaque exterior geometry over the existing wall. No operable door, interior stair, or new collision is modeled.',
            'The formal east entry, brick court surfacing, neighboring wings and present-day door hardware were held.',
        ],
    }
    (d/'receipt.json').write_text(__import__('json').dumps(report,indent=2)+'\n')
    print(CANDIDATE, candidate_sha, error, observations)


if __name__ == '__main__':
    main()
