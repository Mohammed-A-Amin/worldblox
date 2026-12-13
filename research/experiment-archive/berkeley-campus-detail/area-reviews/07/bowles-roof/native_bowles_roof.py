"""Pack the survey-fitted Bowles roof on its exact V9 building and eave."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.architectural_materials import metric_uv
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

HOST='r01_c08_w24025052_0_0_0_building'; ROOF=HOST+'-roof-finish'; WALL=HOST+'-wall-finish'; PROXY='Collision-'+HOST


prior_roof = Path(__file__).resolve().parents[2] / '14/dwinelle-roof'
sys.path.insert(0, str(prior_roof))
from native_dwinelle_roof import _pmesh, _plan, _uvs, _volume


def apply_bowles_roof(place, manifest, evidence, reference):
    place=Path(place); evidence=Path(evidence); reference=Path(reference)
    report=read(evidence/'bowles-evidence.json'); source_asset=evidence/'bowles-measured-roof.npz'
    origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=.28
    if not np.array_equal(report['origin'],origin) or checksum(source_asset)!=report['asset_sha256'] or checksum(reference)!=report['reference_cells_sha256']:
        raise ValueError('Bowles roof source and registered geographic frame differ')
    source=checksum(place); sidecar=place.with_name('conversion.json'); prior=sidecar.read_bytes()
    tree=ET.parse(place); root=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(root)['WorldbloxPreview']); arrays=children_by_name(payload['Geometry'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if json.loads(prior)!={'place':place.name,**meta} or meta['metersPerStud']!=scale:
        raise ValueError('Bowles roof requires a synchronized native archive')
    parts=meta['meshes']; selection={row['node']:row for row in parts if row['node'] in {HOST,WALL,ROOF,PROXY}}
    if selection.keys()!={HOST,WALL,ROOF,PROXY} or tuple(selection[n]['faces'] for n in (HOST,WALL,ROOF,PROXY))!=(64,3559,64,266):
        raise ValueError('Bowles original host geometry does not match its identified roof')

    def decode(name):
        info=selection[name]
        columns=[x.astype(float) for x in geometry_columns(info,_native_blob(arrays[info['key']]))]
        columns[0]=(columns[0]+info['center'])*scale+origin
        return columns

    original=decode(ROOF); metadata=selection[ROOF]
    with np.load(source_asset) as archive:
        mesh=trimesh.Trimesh(archive['vertices'],archive['faces'],process=False)
        clay=archive['clay_tile']
    original_plan=_plan(original[0]); plan=_plan(mesh.triangles)
    if original_plan.symmetric_difference(plan).area>.001 or not np.allclose(_pmesh(original[0]).bounds[:,1],report['source_roof_range_m'],rtol=0,atol=.001):
        raise ValueError('Bowles roof does not match the current footprint and native elevation range')
    edges=mesh.edges_unique[np.bincount(mesh.edges_unique_inverse)==1]
    border=mesh.vertices[np.unique(edges)]; nearest=_pmesh(original[0]); rays=mesh_heights(nearest,border[:,[0,2]])
    valid=np.isfinite(rays)
    if valid.sum()<150 or abs(border[valid,1]-rays[valid]).max()>.001:
        raise ValueError('Bowles roof candidate breaks the exact packed masonry seam')
    if len(original)!=3:
        raise ValueError('Unexpected native Bowles roof attribute layout')
    donor,=(row for row in parts if row['node']=='r02_c04_w24024508_0_0_0_building_clay_tile-roof-finish')
    if donor['maps']['ColorMap']==metadata['maps']['ColorMap'] or len(clay)!=len(mesh.faces):
        raise ValueError('Bowles mixed roof material controls differ from the proven library clay')
    products=[]
    decoded=[]
    for mask, is_clay in ((~clay, False), (clay, True)):
        positions=mesh.triangles[mask]
        a=(positions-origin)/scale-metadata['center']
        normals=np.repeat(mesh.face_normals[mask,None,:],3,axis=1)
        if is_clay:
            texture=metric_uv(_pmesh(positions), 'clay_tile').visual.uv.copy()
            texture[:,1]=1-texture[:,1]
            uv=texture.reshape(-1,3,2)
        else:
            uv=_uvs(original,positions)
        blob,counts=pack_corners([(a,'<f4'),(normals,'<f4'),(uv,'<f4')])
        packed={**metadata,'faces':len(positions),'counts':counts}
        if is_clay:
            packed.update(node=ROOF[:-len('-roof-finish')]+'_survey_clay_tile-roof-finish', key='bowles07-survey-clay-tile', maps=donor['maps'])
            if packed['key'] in arrays:
                raise ValueError('Bowles surveyed roof already exists in the source place')
        decoded.append((geometry_columns(packed,blob)[0].astype(float)+packed['center'])*scale+origin)
        products.append((packed,blob))
    new_roof=_pmesh(np.concatenate(decoded))
    cells=np.load(reference); inside=shapely.contains_xy(original_plan.buffer(-.75),*cells[:,:2].T)
    observed=cells[inside,2]-report['heldout_datum_offset_m']
    predicted=mesh_heights(new_roof,cells[inside,:2]); expect=report['held_out_reference']['after']
    assert len(predicted)==expect['samples'] and np.isfinite(predicted).all()
    error=abs(predicted-observed); holdout={'samples':len(error),'mae_m':float(error.mean()),'p90_m':float(np.quantile(error,.9))}
    assert abs(holdout['mae_m']-expect['mae_m'])<.00003 and abs(holdout['p90_m']-expect['p90_m'])<.00003
    geom=payload['Geometry']
    geom.remove(arrays[metadata['key']]);parts.remove(metadata)
    for info, blob in products:
        put_bytes(geom,info['key'],blob); parts.append(info)
    new_proxy=_volume(mesh,decode(PROXY)[0],original[0],decode(HOST)[0]); collision_count=None
    if new_proxy is not None:
        _,_,tmp,tex,stage=preview_document('Bowles collision roof',scale)
        pack_node(np.eye(4),new_proxy.copy().apply_translation(-origin),{},np.zeros(3),scale,tmp,tex,stage,PROXY,'r01_c08')
        # A Roblox collision chunk is split before convex decomposition. A
        # split open shell is less defensible than keeping the verified collider.
        if len(stage['meshes'])==1:
            pieces=children_by_name(tmp)
            old=selection[PROXY]; item,=stage['meshes']
            parts.remove(old); geom.remove(arrays[old['key']])
            put_bytes(geom,old['key'],_native_blob(pieces[item['key']]))
            parts.append({**item,'key':old['key'],'collisionProxy':True,'walkable':True})
            collision_count=item['faces']
    meta['triangles']=sum(info['faces'] for info in parts); value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    final=_publish(place,tree,meta,sidecar,prior)
    assert json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))==meta and checksum(place)==final
    return {**report,'input_place_sha256':source,'place_sha256':final,'mesh_parts':len(parts),'triangle_count':meta['triangles'],
            'mesh_triangles':{info['node']:info['faces'] for info,_ in products},'packed_independent_lidar':holdout,'collision_replacement_faces':collision_count,
            'collision_policy':'Exact base and plan with closed roof-matched proxy' if collision_count else 'Existing collision proxy retained; only the visual roof was replaced',
            'native_roof_material_maps':{info['node']:info['maps'] for info,_ in products}}


if __name__=='__main__':
    print(json.dumps(apply_bowles_roof(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).parent,
                           Path('.cache/return-roofs-campus/w24025052-reference.npy')),indent=2))
