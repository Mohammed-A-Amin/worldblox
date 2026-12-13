"""Pack the accepted two-flight Berkleaf tree batch without changing existing trees."""
import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.export import write_json
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

STOCK_KINDS={'ground','bark','foliage','branches','concrete','pavers','gravel','asphalt','brick','wood','wood-deck','berkleaf'}


def _stock(meta,tiles):
    return {i['key']:i for i in meta['meshes'] if i['node'][:7] in tiles and i['node'][8:].split('_')[0] in STOCK_KINDS}


def _targets(meta,tiles,blob):
    return {f'{i["node"]}:{i["chunk"]}':{'sha256':sha256(blob(key)).hexdigest(),'faces':i['faces'], 'center':i['center']}
            for key,i in _stock(meta,tiles).items()}


def freeze_stock(place, evidence):
    receipt=read(evidence/'central-berkleaf-evidence.json')
    if checksum(place)!=receipt['source_place_sha256']:
        raise ValueError('Wrong input for the Berkleaf crown stock freeze')
    tiles={row['tile'] for row in receipt['trees']}
    meta=read(place.with_name('conversion.json'))
    parts=defaultdict(dict)
    for (_,key,chunk),value in streamed_values(place,{'Geometry'},keys=_stock(meta,tiles)):
        parts[key][chunk]=value
    body=_targets(meta,tiles,lambda key:base64.b64decode(''.join(parts[key][part] for part in sorted(parts[key])),validate=True))
    write_json(evidence/'central-berkleaf-stock.json',body)


def apply_berkleaf_trees(place, manifest, evidence):
    place=Path(place); evidence=Path(evidence)
    receipt=read(evidence/'central-berkleaf-evidence.json'); expected=read(evidence/'central-berkleaf-stock.json')
    asset=evidence/'central-berkleaf-observed-trees.glb'
    if checksum(asset)!=receipt['asset_sha256'] or not np.array_equal(receipt['origin_m'],manifest['assembled_origin_east_up_south_m']):
        raise ValueError('Berkleaf trees use a different source asset or geographic frame')
    if checksum(evidence/'layer31-tree-measurements.json')!=receipt['source_tree_capture_sha256']:
        raise ValueError('Berkleaf tree inventory has drifted from the compiled batch')
    conversion=place.with_name('conversion.json'); original=conversion.read_bytes(); source=checksum(place); tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if meta['metersPerStud']!=.28 or json.loads(original)!={'place':place.name,**meta}:
        raise ValueError('Berkleaf tree archive needs a matching native sidecar and scale')
    tiles={row['tile'] for row in receipt['trees']}
    arrays=children_by_name(payload['Geometry'])
    if _targets(meta,tiles,lambda key:_native_blob(arrays[key]))!=expected:
        raise ValueError('Berkleaf tree stock canopy or path support changed in the target tiles')
    scene=trimesh.load_scene(asset,process=False)
    intended={f'{row["tile"]}_berkleaf_{row["id"]}_{role}' for row in receipt['trees'] for role in ('trunk','crown')}
    if set(scene.graph.nodes_geometry)!=intended or intended & {row['node'] for row in meta['meshes']}:
        raise ValueError('Berkleaf batch has missing/duplicate crown and trunk identities')
    _,_,construction,images,staged=preview_document('Berkleaf measured tree placement',.28)
    for name in sorted(intended):
        pose,key=scene.graph[name]; body=scene.geometry[key]
        if body.visual.kind!='vertex' or not np.isfinite(body.vertices).all():
            raise ValueError('Berkleaf archive has invalid vertex colors or geometry')
        pack_node(pose,body,{'vertex_colors':body.visual.vertex_colors},np.zeros(3),.28,
                  construction,images,staged,name,name[:7])
    mesh_arrays=children_by_name(construction)
    new_faces={}
    row_by_id={str(r['id']):r for r in receipt['trees']}; origin=np.asarray(receipt['origin_m'])
    for entry in staged['meshes']:
        newkey='berkleaf74-'+entry['node']+'-'+str(entry['chunk'])
        if newkey in arrays or entry['maps']:
            raise ValueError('Berkleaf mesh would overwrite an existing payload')
        blob=_native_blob(mesh_arrays[entry['key']])
        vertices=(geometry_columns(entry,blob)[0].astype(float)+entry['center'])*.28+origin
        row=row_by_id[entry['node'].split('_')[-2]]
        if entry['node'].endswith('_crown'):
            if abs(vertices[:,:,1].max()-(row['stem_ground_navd88_m']+row['inventory_height_m']))>.0001:
                raise ValueError('Berkleaf crown has moved from its bounded inventory height')
        elif not .075 <= row['stem_ground_navd88_m']-vertices[:,:,1].min() <= .10:
            raise ValueError('Berkleaf trunk does not seat at packed ground')
        put_bytes(payload['Geometry'],newkey,blob)
        new_faces[entry['node']]=entry['faces']
        meta['meshes'].append({**entry,'key':newkey,'walkable':False})
    meta['triangles']=sum(info['faces'] for info in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    final=_publish(place,tree,meta,conversion,original)
    existing=json.loads(next(data for _,data in streamed_values(place,{'manifest'})))
    assert checksum(place)==final and existing==meta
    return {**receipt,'input_place_sha256':source,'place_sha256':final,'native_triangles':meta['triangles'],'mesh_parts':len(meta['meshes']),
            'mesh_triangles':new_faces,'preserved_native_terrain_canopy_and_paving_chunks':len(expected),
            'limitations':'Crown extent is constrained by airborne vegetation records; vertical spread and individual branches are estimated.'}


if __name__=='__main__':
    directory=Path(sys.argv[3]) if len(sys.argv)>3 else Path(__file__).parent
    if sys.argv[1]=='freeze':
        freeze_stock(Path(sys.argv[2]),directory)
    else:
        print(json.dumps(apply_berkleaf_trees(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),directory),indent=2))
