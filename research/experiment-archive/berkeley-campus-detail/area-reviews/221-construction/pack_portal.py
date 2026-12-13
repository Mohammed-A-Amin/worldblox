"""Pack the independently measured west portal head and immediate cheek returns."""
import base64
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, once
from merge_checked_native import additions, field, folder_body, group_bytes, open_mapping
from merge_checked_native import packed_group, scoped_ids, layout, index_layout, serialized, write_with_edits
from worldblox.studio_preview import pack_node

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent
BASE = once(WORK / 'ground-photo-campus-v21-verified')
PATCH = HERE / 'Hearst Mining west portal - V21 candidate.rbxlx'
CONTROLS = json.loads((HERE / 'controls.json').read_text())
ORIGIN = np.array(CONTROLS['origin_east_up_south_m'])
ENTRANCE = np.array(CONTROLS['west_entrance_east_south_m'])
FRAME = np.array(CONTROLS['axis_and_outward_east_south'])
NODE = 'r00_c05_w24024353_west_portal_masonry'
# Bounds are station, NAVD88 height, and outward offset in metres.
BOUNDS = {
    'head': [[-2.40, 104.68, 8.05], [.88, 105.60, 8.75]],
    'south_cheek': [[-2.72, 102.08, 8.05], [-2.40, 105.60, 9.85]],
    'north_cheek': [[.88, 102.08, 8.05], [1.20, 105.60, 9.85]],
}

def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def world(local):
    plan = local[:,[0,2]] @ FRAME + ENTRANCE
    return np.column_stack([plan[:,0], local[:,1], plan[:,1]])

def local(points):
    plan = (points[..., [0,2]] - ENTRANCE) @ FRAME.T
    return np.stack([plan[...,0], points[...,1], plan[...,1]],axis=-1)

assert digest(BASE) == CONTROLS['sha256']
pieces = []
for lo,hi in BOUNDS.values():
    low, high = np.array(lo), np.array(hi)
    box = trimesh.creation.box(extents=high-low)
    box.apply_translation((low+high)/2)
    box.vertices = world(box.vertices)
    # The station-height-outward basis reverses winding in east-up-south.
    if box.volume < 0:
        box.invert()
    pieces.append(box)
mesh = trimesh.util.concatenate(pieces)
arrays = ET.Element('Geometry')
with open_mapping(BASE) as baseline:
    mstart,mend,original = field(baseline,'manifest')
    manifest = json.loads(json.dumps(original))
    scale = manifest['metersPerStud']
    pos = folder_body(baseline,'Geometry')
    color = np.tile(np.array([201,197,185,255],dtype=np.uint8),(len(mesh.vertices),1))
    pack_node(np.eye(4),mesh,{'vertex_colors':color},-ORIGIN,scale,arrays,ET.Element('Images'),manifest,NODE,None)
    row = manifest['meshes'][-1]
    assert row['faces']==36 and row['node']==NODE and not row.get('walkable')
    manifest['triangles'] += row['faces']
    write_with_edits(baseline, PATCH, [(mstart,mend,serialized(manifest)), (pos,pos,ET.tostring(arrays[0]))])
    spec = {'key':'221-hearst-mining-west-portal','baseline':str(BASE),'patch':str(PATCH),
            'patch_sha256':digest(PATCH),'nodes':f'^{NODE}$'}
    with open_mapping(PATCH) as exported:
        new_start,new_end,new = field(exported,'manifest')
        assert new == manifest
        assert not scoped_ids(index_layout(layout(baseline)),exported,None)
        replay = additions(json.loads(json.dumps(original)),original,new,baseline,baseline,exported,spec)
        assert len(replay[1])==len(replay[3])==1 and not replay[0] and not replay[2]
        key=row['key']
        block=group_bytes(exported,'Geometry',key)
        payload=base64.b64decode(b''.join(re.findall(rb'<string name="Value">([^<]+)',block)),validate=True)
        xyz,normals,*_=geometry_columns(row,payload)
        points=local((xyz.astype(float)+row['center'])*scale+ORIGIN)
        np.testing.assert_allclose(points.min((0,1)),[-2.72,102.08,8.05],atol=1e-5)
        np.testing.assert_allclose(points.max((0,1)),[1.20,105.60,9.85],atol=1e-5)
        actual = [np.count_nonzero(np.all(np.isclose(points[:,:,2],8.75,atol=1e-5),axis=1)),
                  np.count_nonzero(np.all(np.isclose(points[:,:,1],104.68,atol=1e-5),axis=1))]
        assert actual==[2,2]
        # Hash the entire candidate with just the new group and manifest change undone.
        a,b=packed_group(exported,'Geometry',key)
        rewrites=sorted([(new_start,new_end,baseline[mstart:mend]),(a,b,b'')])
        restored=hashlib.sha256()
        previous=0
        for start,end,content in rewrites+[(len(exported),len(exported),b'')]:
            for offset in range(previous,start,2<<20):
                restored.update(exported[offset:min(offset+(2<<20),start)])
            restored.update(content)
            previous=end
        assert restored.hexdigest()==CONTROLS['sha256']
        np.savez(HERE/'packed-portal.npz',points=points,normals=normals)
receipt = {
    'status':'passed','feature_id':'w24024353','merge_spec':spec,
    'baseline_sha256':CONTROLS['sha256'],'node':NODE,'bounds_station_navd88_outward_m':BOUNDS,
    'native_checks':{'new_meshes':1,'new_faces':36,'walkable':False,'placement_changes':0,
                     'replay_report':replay[3],
                     'candidate_restored_sha256':restored.hexdigest(),
                     'mesh_payload_sha256':hashlib.sha256(payload).hexdigest()},
    'provenance':{
        'photo':'../../accessibility-photos/2ec34c31144be8be33.jpg',
        'photo_sha256':'63db7f21c3f1e1ce9c6a0a86ba0c73f0243d405892e7aac9ea6f0996ca93799b',
        'context_photo':'reference-side.jpg',
        'map':'OSM way 24024353 and west doorway node 12646995362, registered using the V21 Rebuilt manifest',
        'metric_fit':'2021 Alameda airborne lidar. Underside inferred from the lowest coherent lintel-face band near 104.65–104.82 m; lip near 8.75 m outward. Side return edges follow mid-height clusters near stations -2.40 and +0.88 m. The 2018 flight corroborates the upper deck, with sparse returns at the face.',
    },
    'limitations':[
        'Offline visual masonry only. The immediate jambs end inside the surveyed retaining-wall region. Their thickness and hidden back edge are simplified.',
        'V21 uses continuous graded terrain at the opening. No terrain excavation, collision, full passage, stairs, or walking improvement was attempted.',
        'Vertex color approximates the pale stone-like finish in the photo. No photographic pixels were embedded.'
    ],
}
(HERE/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt['native_checks'],indent=2))
