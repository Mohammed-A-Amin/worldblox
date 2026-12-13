"""Mount the observed east wall molding on the exact V21 native Wheeler shell."""
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely.geometry import Polygon

from merge_checked_native import (
    additions, field, folder_body, index_layout, layout, open_mapping,
    scoped_ids, serialized, write_with_edits,
)
from surveyed_crossings import checksum
from worldblox.export import linear_colors
from worldblox.studio_preview import pack_node, preview_document
from probe import (
    AXIS, BASE, CONTROL, EDGE, EDGE_ID, NORMAL, ORIGIN, OUT, RELEASE, START, decode, local, survey,
)

BASE_HASH = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
KEY = '217-wheeler-east-stone-molding'
NODE = 'r03_c04_r7981332_east_stone_molding'
PATCH = OUT / 'Wheeler Hall - East Stone Molding.rbxlx'
START_STATION = .035
END_STATION = EDGE['length_m'] - .035
# The survey molding is above its windows. Retain that relationship on V21,
# whose upper aperture heads are at 106.189 m. Set the back into the shell.
PROFILE = [(-.025,106.21),(.10,106.21),(.10,106.28),(.19,106.31),
           (.23,106.38),(.23,106.45),(-.025,106.45)]

def make_mesh():
    mesh = trimesh.creation.extrude_polygon(Polygon(PROFILE), END_STATION-START_STATION)
    # Extrusion axes are depth, elevation, station. Pack in assembled campus axes.
    transform = np.eye(4)
    transform[:3,:3] = np.column_stack(([NORMAL[0],0,NORMAL[1]], [0,1,0],
                                         [AXIS[0],0,AXIS[1]]))
    x, z = START + AXIS * START_STATION
    transform[:3,3] = [x,0,z]
    mesh.apply_transform(transform)
    assert mesh.is_volume
    mesh.visual.vertex_colors = [170, 165, 154, 255]
    return mesh

def measure_survey():
    evidence = {}
    for label in ('primary','evaluation_only'):
        observations = survey(label)
        evidence[label] = {}
        for target, elevation, depth in (
                ('wall', (101,104), (.73,1.25)),
                ('ledge', (105.50,105.75), (.80,1.40))):
            u, d, y = observations.T
            subset = observations[(u>=2)&(u<30)&(d>=depth[0])&(d<depth[1])&
                                  (y>=elevation[0])&(y<elevation[1])]
            evidence[label][target] = dict(
                returns=len(subset), elevation_limits_m=elevation,
                median_east_offset_m=float(np.median(subset[:,1])) if len(subset) else None)
    primary = evidence['primary']
    delta = primary['ledge']['median_east_offset_m']-primary['wall']['median_east_offset_m']
    assert .16 < delta < .27
    assert abs(evidence['evaluation_only']['ledge']['median_east_offset_m']-
               primary['ledge']['median_east_offset_m']) < .12
    return evidence, delta

def check_mount(before, baseline, scale):
    row, = [r for r in before['meshes'] if r['node'].endswith('r7981332_0_0_0_building-wall-finish')]
    triangles, _ = decode(baseline,row,scale)
    points = local(triangles)
    plane = np.max(abs(points[:,:,2]),axis=1) < .002
    polygon = trimesh.Trimesh(vertices=points[plane].reshape(-1,3),
                              faces=np.arange(points[plane].size//3).reshape(-1,3),process=False)
    stations = np.r_[START_STATION, np.linspace(.3,31.95,65),END_STATION]
    probes = np.array([[s,y,.35] for s in stations for y in (106.211,106.445)])
    hits, indices, _ = polygon.ray.intersects_location(probes,[[0,0,-1]]*len(probes))
    assert len(set(indices)) == len(probes), probes[sorted(set(range(len(probes)))-set(indices))].tolist()
    error = float(np.max(abs(hits[:,2])))
    assert error < .002
    return len(probes), error

def check_outside_bytes(before, after, edits):
    position = offset = 0
    for start,end,content in sorted(edits):
        for cursor in range(position,start,4<<20):
            stop = min(start,cursor+(4<<20))
            assert after[cursor+offset:stop+offset] == before[cursor:stop]
        offset += len(content) - (end-start)
        position = end
    for cursor in range(position,len(before),4<<20):
        stop = min(len(before),cursor+(4<<20))
        assert after[cursor+offset:stop+offset] == before[cursor:stop]
    assert len(after) == len(before)+offset

def main():
    assert checksum(BASE) == BASE_HASH
    assert set(EDGE['members']) == {'r7981332','w558624075'}
    evidence, projection = measure_survey()
    mesh = make_mesh()
    with open_mapping(BASE) as frozen:
        start,stop,before = field(frozen,'manifest')
        scale = before['metersPerStud']
        assert scale == CONTROL['meters_per_stud']
        probes, plane_error = check_mount(before,frozen,scale)
        _,_,geometry,images,packed = preview_document('Wheeler east molding',scale)
        bounds, = pack_node(np.eye(4),mesh,{'vertex_colors':linear_colors(mesh.visual.vertex_colors)},
                            -ORIGIN,scale,geometry,images,packed,NODE,'r03_c04')
        row, = packed['meshes']
        row.update(key='wheeler-east-stone-molding-v21',walkable=False)
        geometry[-1].find("Properties/string[@name='Name']").text = row['key']
        assert all(r['key']!=row['key'] and r['node']!=NODE for r in before['meshes'])
        lo,hi = np.asarray(before['bounds'])
        assert np.all(bounds[0]>=lo) and np.all(bounds[1]<=hi)
        after = {**before,'meshes':[*before['meshes'],row],'triangles':before['triangles']+row['faces']}
        insert = folder_body(frozen,'Geometry')
        edits = [(start,stop,serialized(after)),(insert,insert,ET.tostring(geometry[-1]))]
        write_with_edits(frozen,PATCH,edits)
        spec = dict(key=KEY,baseline=str(BASE),patch=str(PATCH),patch_sha256=checksum(PATCH),
                    nodes='^'+re.escape(NODE)+'$')
        with open_mapping(PATCH) as candidate:
            reopened = field(candidate,'manifest')[2]
            assert reopened == after
            assert not scoped_ids(index_layout(layout(frozen)),candidate,None)
            _, added, images_added, report = additions(
                {**before,'meshes':list(before['meshes'])},before,reopened,frozen,frozen,candidate,spec)
            assert len(added)==1 and not images_added and [r['node'] for r in report]==[NODE]
            actual, _ = decode(candidate,row,scale)
            error = float(np.max(abs(actual-mesh.triangles)))
            assert error < .00003
            check_outside_bytes(frozen,candidate,edits)
    assert checksum(BASE) == BASE_HASH
    receipt = dict(
        status='native_mesh_verified', baseline_sha256=BASE_HASH, merge_spec=spec,
        features=EDGE['members'], mapped_edge=EDGE_ID, wall_frame=EDGE,
        assembled_origin_east_up_south_m=ORIGIN.tolist(), meters_per_stud=scale,
        mesh=row, merge_dry_run=report, extent_along_wall_m=[START_STATION,END_STATION],
        profile_depth_elevation_m=PROFILE, primary_relative_projection_m=projection, survey=evidence,
        native_host_wall_probes=probes, max_host_plane_error_m=plane_error,
        maximum_packed_vertex_error_m=error,
        checks=['V21 SHA-256 verified before and after', 'Both profile heights supported by the host wall at sampled stations',
                'Native readback matched proposed triangles', 'Exact-node merge dry run added one mesh and no images',
                'All original bytes outside the manifest matched, including the south landing and exterior circulation',
                'Zero procedural placement changes'],
        sources=[
            dict(role='east profile and span',url='https://commons.wikimedia.org/wiki/File:UC-Berkeley-025-wheeler-hall-and-library.jpg',
                 file='sather-tower-1280.jpg',sha256=checksum(OUT/'sather-tower-1280.jpg'),
                 observation='A continuous pale cornice beneath the green eave across the recessed central east wall.'),
            dict(role='ground-view masonry context at southeast corner',
                 url='https://commons.wikimedia.org/wiki/File:Wheeler_Hall_-_panoramio.jpg',
                 file='panoramio-reference.jpg',sha256=checksum(OUT/'panoramio-reference.jpg'),
                 observation='Projecting horizontal granite profiles are visible on the southeast returns. The main east run is out of view.'),
            dict(role='wall and projection control',file='build/wall-observability/{primary,evaluation_only}_lidar.npz',
                 map='build/wall-observability/edges.json',coordinate_control=str(RELEASE/'Rebuilt/geometry/manifest.json')),
        ],
        limitations=[
            'The molded profile is simplified and color is approximate. Projection is wall-relative because the survey backing plane is approximately 1 m exterior to the V21 plane.',
            'The profile is 0.71 m above its survey interval so it clears the existing V21 window heads, as the cornice does in the photograph.',
            'The existing roof, window bays and occluded lower east frontage are held.',
            'Native byte and geometry verification only. Studio visualization and walking were outside scope.',
        ],
    )
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'Verified {row["faces"]} faces, {probes} mount probes, {error:.3g} m maximum vertex error.')

if __name__ == '__main__':
    main()
