"""Replay Stanley Hall's survey-fitted roof decks in a compatible native place."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.architectural_materials import metric_uv
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'14/dwinelle-roof'))
from native_dwinelle_roof import _plan, _pmesh, _volume


def apply_stanley_roofs(place, manifest, evidence, reference_dir):
    place=Path(place);evidence=Path(evidence);reference_dir=Path(reference_dir)
    receipt=read(evidence/'stanley-evidence.json'); archive=evidence/'stanley-measured-roofs.npz'
    start=checksum(place); origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=manifest['meters_per_stud']
    if not np.array_equal(origin,receipt['origin']) or checksum(archive)!=receipt['asset_sha256'] or scale!=.28:
        raise ValueError('Stanley measured roofs are registered in a different frame')
    conversion=place.with_name('conversion.json'); prior=conversion.read_bytes()
    tree=ET.parse(place);root=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(root)['WorldbloxPreview']); value=_value(payload['manifest'])
    meta=json.loads(value.text); geom=payload['Geometry'];arrays=children_by_name(geom); native={entry['node']:entry for entry in meta['meshes']}
    if json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Stanley native package and conversion file have diverged')
    flat=native['r01_c06_w473598398_0_0_0_building-roof-finish']['maps']

    def readback(info):
        return (geometry_columns(info,_native_blob(arrays[info['key']]))[0].astype(float)+info['center'])*scale+origin

    def replace(old,new,blob):
        geom.remove(arrays[old['key']]);put_bytes(geom,new['key'],blob)
        entries=meta['meshes'];entries[entries.index(old)]=new

    outputs={}
    with np.load(archive) as models:
        for feature,record in receipt['decks'].items():
            host=f'r01_c06_{feature}_0_0_0_building'; name=host+'-roof-finish'; proxy='Collision-'+host
            info=native[name]; old=readback(info)
            mesh=trimesh.Trimesh(models[feature+'_vertices'],models[feature+'_faces'],process=False)
            outline=_plan(old)
            if info['faces']!=record['source_roof_faces'] or outline.symmetric_difference(_plan(mesh.triangles)).area>.001:
                raise ValueError(f'Stanley roof footprint changed at {feature}')
            if not np.allclose(_pmesh(old).bounds[:,1],record['old_height_range_navd88_m'],atol=.001,rtol=0):
                raise ValueError(f'Stanley roof elevation changed at {feature}')
            uv=metric_uv(mesh,'membrane_roof').visual.uv.copy(); uv[:,1]=1-uv[:,1]
            attr=(mesh.triangles-origin)/scale-info['center'];normals=np.repeat(mesh.face_normals[:,None],3,axis=1)
            blob,counts=pack_corners([(attr,'<f4'),(normals,'<f4'),(uv.reshape(-1,3,2),'<f4')])
            packed={**info,'counts':counts,'faces':len(mesh.faces),'maps':flat}
            decoded=(geometry_columns(packed,blob)[0].astype(float)+info['center'])*scale+origin
            reference=reference_dir/(feature+'-reference.npy')
            if checksum(reference)!=record['reference_sha256']: raise ValueError('Stanley holdout evidence changed')
            cells=np.load(reference); inside=shapely.contains_xy(outline.buffer(-.75),*cells[:,:2].T)&(cells[:,2]>record['ground_cutoff_m'])
            score=mesh_heights(_pmesh(decoded),cells[inside,:2]); expected=cells[inside,2]-record['reference_datum_offset_m']
            if len(score)!=record['holdout']['after']['samples'] or not np.isfinite(score).all():
                raise ValueError(f'Stanley packed roof lost held-out samples at {feature}')
            error=abs(score-expected); mae=float(error.mean()); p90=float(np.quantile(error,.9))
            if abs(mae-record['holdout']['after']['mae_m'])>.00003 or abs(p90-record['holdout']['after']['p90_m'])>.00003:
                raise ValueError(f'Stanley packed fit moved from the verified roof at {feature}')
            replace(info,packed,blob)

            original=native[proxy]; collision=_volume(mesh,readback(original),old,readback(native[host])); closed_faces=None
            if collision is not None:
                _,_,geom_trial,images,stage=preview_document('Stanley closed roof',scale)
                pack_node(np.eye(4),collision.copy().apply_translation(-origin),{},np.zeros(3),scale,
                          geom_trial,images,stage,proxy,'r01_c06')
                if len(stage['meshes'])==1:
                    item,=stage['meshes']; payload_blob=_native_blob(children_by_name(geom_trial)[item['key']])
                    corners=geometry_columns(item,payload_blob)[0].reshape(-1,3)
                    pts,idx=np.unique(corners,axis=0,return_inverse=True)
                    closed=trimesh.Trimesh(pts,idx.reshape(-1,3),process=False)
                    if closed.is_volume:
                        packed_proxy={**item,'key':original['key'],'walkable':True,'collisionProxy':True}
                        replace(original,packed_proxy,payload_blob);closed_faces=packed_proxy['faces']
            outputs[feature]={'node':name,'roof_faces':len(mesh.faces),'single_chunk_watertight_proxy_faces':closed_faces,
                              'packed_holdout':{'samples':len(score),'mae_m':mae,'p90_m':p90}}
    meta['triangles']=sum(info['faces'] for info in meta['meshes']);value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    assert json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))==meta and checksum(place)==digest
    return {**receipt,'input_place_sha256':start,'place_sha256':digest,'mesh_parts':len(meta['meshes']),
            'triangle_count':meta['triangles'],'native_decks':outputs,
            'mesh_triangles':{info['node']:info['roof_faces'] for info in outputs.values()},
            'material':'Existing membrane-roof PBR on both observed flat or terraced decks.'}


if __name__=='__main__':
    print(json.dumps(apply_stanley_roofs(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).parent,
        Path('.cache/return-roofs-campus')),indent=2))
