from hashlib import file_digest
import json
import re
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from shapely.geometry import LineString

from merge_checked_native import additions, field, folder_body, open_mapping, serialized, write_with_edits
from probe import BASE, CONTROL, DETAIL, HERE, HOST, ORIGIN, controls, load_place, mesh, mesh_heights, once, section, world
from worldblox.studio_preview import pack_node

BASE_SHA = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
NODE = 'r01_c05_r6411209_west-entry-opener-and-plaque'

def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()

def main():
    baseline = once(BASE).resolve()
    assert digest(baseline) == BASE_SHA
    before = load_place(baseline)
    position, along, outward = controls(before)
    host = next(row for row in before[0]['meshes'] if row['node'] == HOST)
    wall = mesh(section(world(host,before),position,along,outward))
    assert outward[0] < -.95 and along[1] < -.95
    # Looking inward from the west, viewer-right is south, opposite the stored wall direction.
    def ray(station,height):
        return mesh_heights(wall,np.column_stack(np.broadcast_arrays(station,height)))
    corners = mesh_heights(wall,np.array([[-4.55,0],[-4.50,0]]))
    assert corners[1]-corners[0] > 1.5
    stations = np.array([-4.45,-4.0])
    depths = ray(stations,np.zeros(2))
    slope, intercept = np.polyfit(stations,depths,1)
    door_sill = -1.07
    components = [
        ('charcoal opener housing',-4.25,.15,door_sill+.055,door_sill+1.045,.064,[42,44,44,255]),
        ('blue wall plaque',-4.21,.205,door_sill+1.50,door_sill+1.595,.021,[32,46,74,255]),
    ]
    transform = np.eye(4)
    transform[[0,2],0] = along + slope*outward
    transform[[0,2],2] = outward
    transform[[0,2],3] = position[[0,2]] + intercept*outward
    transform[1,3] = position[1]
    meshes,colors,records = [],[],[]
    for name,s,width,lo,hi,front,rgba in components:
        stations = np.linspace(s-width/2,s+width/2,5)
        sample = np.array([(x,y) for x in stations for y in np.linspace(lo,hi,5)])
        depth = mesh_heights(wall,sample)
        residual = float(np.max(abs(depth-(sample[:,0]*slope+intercept))))
        assert residual < .002
        back = -.012
        part = trimesh.creation.box([width,hi-lo,front-back])
        part.apply_translation([s,(lo+hi)/2,(front+back)/2])
        part.apply_transform(transform)
        assert part.is_volume
        meshes.append(part)
        colors.extend([rgba]*len(part.vertices))
        records.append(dict(name=name,width_m=width,height_m=hi-lo,projection_m=front,
            host_probes=len(sample),max_host_plane_residual_m=residual,
            minimum_wall_overlap_m=-back-residual,minimum_exposed_projection_m=front-residual))
    geometry = trimesh.util.concatenate(meshes)
    ring = np.genfromtxt(DETAIL/'area-reviews/06/evans-ring-probes.csv',delimiter=',',names=True)
    ring_line = LineString(np.c_[ring['east_m'],ring['south_m']])
    from shapely.geometry import MultiPoint
    footprint = MultiPoint(geometry.vertices[:,[0,2]]).convex_hull
    distance = footprint.distance(ring_line)
    assert distance > 2.5
    cutter = np.load(DETAIL/'area-reviews/06/evans-cutter.npz')
    cutter_tri = cutter['vertices'][cutter['faces']]
    # Check the full horizontal Boolean cutter projection, independent of hardware height.
    from shapely import polygons, union_all
    flat = cutter_tri[:,:,[0,2]]
    footprint_cut = union_all([p for p in polygons(flat) if p.area > 1e-7])
    assert not footprint.intersects(footprint_cut)
    photo_names = ['0770742d8b6ac131ff.jpg','c7adb21aeb921c09d6.jpg']
    sources = [
        dict(path=str((DETAIL/'accessibility-photos'/name).resolve()),
             sha256=digest(DETAIL/'accessibility-photos'/name)) for name in photo_names
    ]
    output = HERE/'Evans Hall west frontage - V21.rbxlx'
    with open_mapping(baseline) as source:
        start,end,meta = field(source,'manifest')
        raw_manifest = source[start:end]
        arrays,images = ET.Element('Geometry'),ET.Element('Images')
        pack_node(np.eye(4),geometry.copy().apply_translation(-ORIGIN),
                  {'vertex_colors':np.asarray(colors,dtype=np.uint8)},np.zeros(3),meta['metersPerStud'],
                  arrays,images,meta,NODE,'r01_c05')
        meta['triangles'] += len(geometry.faces)
        row = meta['meshes'][-1]
        assert row['node'] == NODE and row['faces'] == len(geometry.faces) and len(arrays) == 1
        assert row['key'] not in before[2]
        body = folder_body(source,'Geometry')
        asset = ET.tostring(arrays[0], encoding='utf-8')
        write_with_edits(source,output,[(start,end,serialized(meta)),(body,body,asset)])
    spec = dict(key='222-evans-west-entry',baseline=str(baseline),patch=str(output),
                patch_sha256=digest(output),nodes='^'+re.escape(NODE)+'$')
    with open_mapping(output) as candidate, open_mapping(baseline) as source:
        after_start,after_end,new = field(candidate,'manifest')
        after_body = folder_body(candidate,'Geometry')
        assert candidate[after_body:after_body+len(asset)] == asset
        # Inverting the two insertions must recover the exact frozen place bytes.
        import hashlib
        recovered = hashlib.sha256()
        cursor = 0
        for a,b,replacement in sorted([(after_start,after_end,raw_manifest),(after_body,after_body+len(asset),b'')]):
            for offset in range(cursor,a,4<<20):
                recovered.update(candidate[offset:min(offset+(4<<20),a)])
            recovered.update(replacement)
            cursor = b
        for offset in range(cursor,len(candidate),4<<20):
            recovered.update(candidate[offset:offset+(4<<20)])
        assert recovered.hexdigest() == BASE_SHA
        _, old_end, old = field(source,'manifest')
        _, _, stage = field(source,'manifest')
        edits,incoming,maps,transfer = additions(stage,old,new,source,source,candidate,spec)
        assert len(incoming)==1 and transfer[0]['node']==NODE and not edits and not maps
    after = load_place(output)
    assert before[1] == after[1] and before[3:] == after[3:]
    assert all(after[2][key] == value for key,value in before[2].items())
    packed = world(row,after)
    error = float(abs(packed-geometry.triangles).max())
    assert error < 2e-6 and not row.get('walkable') and not row.get('collisionProxy')
    from benchmark_native import geometry_columns
    np.testing.assert_array_equal(geometry_columns(row,after[2][row['key']])[-1],
                                  np.asarray(colors,dtype=np.uint8)[geometry.faces])
    receipt = dict(status='native_mesh_verified',feature_id='r6411209',baseline_sha256=BASE_SHA,
        merge_spec=spec,geometry=dict(components=records,triangles=len(packed),bounds_east_up_south_m=geometry.bounds.tolist(),
        doorway_center_east_up_south_m=position.tolist(),doorway_floor_up_m=position[1]+door_sill,
        right_return_depth_change_m=float(corners[1]-corners[0]),distance_to_ring_centerline_m=distance,
        cutter_footprint_clearance_m=footprint.distance(footprint_cut)),
        sources=dict(photos=sources,current_access='https://odac.berkeley.edu/wayfinding/campus-buildings/evans-hall',
        standing_in_2026='https://alumni.berkeley.edu/california-magazine/2026-summer/what-goes-up/',
        mapped_approach='https://www.openstreetmap.org/way/299781061',
        manifest=dict(path=str(CONTROL),sha256=digest(CONTROL))),
        verification=dict(recovered_original_sha256=recovered.hexdigest(),packed_vertex_error_m=error,
        rgba_exact=True,original_blobs_exact=True,placements_unchanged=True,scoped_merge_transfer=transfer),
        limitations=['Dimensions and colors are image estimates registered to the native wall, not field measurements.',
        'Visual geometry only. Hardware operation and live door status were not verified in person.',
        'West brick apron held. The V21 ground beside the doorway conflicts with the pictured landing, whose full footprint and tie-in grades are unresolved.',
        'Plaque lettering omitted because the image does not resolve it. No Roblox Studio check.'])
    (HERE/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__ == '__main__':
    main()
