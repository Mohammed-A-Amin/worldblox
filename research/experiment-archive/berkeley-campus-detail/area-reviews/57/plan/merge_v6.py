import ast
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, once, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame
from worldblox.export import write_json
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

root=Path.cwd()/'build/berkeley-campus-detail'
area=root/'area-reviews/57/plan'
study=area/'measured-study'
older=root/'ground-photo-campus-v4-verified'
latest=root/'ground-photo-campus-v5-verified'
out=root/'ground-photo-campus-v6-verified'
assert not out.exists()
old_place,latest_place,parts_place=once(older),once(latest),study/'Bauer Wurster west vestibule - Evidence study.rbxlx'
ref=read(study/'study-receipt.json')
reg=read(area/f'registered-west-{older.name}.json')
assert checksum(old_place)==ref['source_place_sha256']==reg['packed_sha256']
assert checksum(parts_place)==ref['study_sha256']
assert read_manifest(latest)['assembled_origin_east_up_south_m']==read_manifest(older)['assembled_origin_east_up_south_m']
origin=np.asarray(read_manifest(latest)['assembled_origin_east_up_south_m'])
start=np.asarray(reg['wall_start_east_south_m'])-origin[[0,2]]
axis=np.asarray(reg['station_unit_east_south'])
frame=WallFrame.from_edge(start,start+axis*59.605417)
scale=.28
host='r03_c07_w669491478_0_0_0_building'
wall,proxy=host+'-wall-finish','Collision-'+host
low,high=ref['native_opening_station_m']
sill=np.mean([r['threshold_navd88_m'] for r in ref['routes']])-origin[1]
cut=(low,high,sill-.65,sill+ref['candidate_header_height_m'])
source=ast.parse((root/'area-reviews/54/candidate.py').read_text())
functions=[fn for fn in source.body if isinstance(fn,ast.FunctionDef) and fn.name in {'clip','halfplane'}]
exec(compile(ast.Module(body=functions,type_ignores=[]),'wall attribute clipping','exec'))


def data(path):
    tree=ET.parse(path)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    nodes=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(nodes['manifest'])
    return tree,nodes,value,json.loads(value.text)


_,study_nodes,_,study_meta=data(parts_place)
asset_meshes={info['node']:info for info in study_meta['meshes'] if info['node']==proxy or 'ground_photo_west' in info['node'] or info['node'].startswith('Collision-wurster-west-column-')}
assert len(asset_meshes)==7
study_arrays=children_by_name(study_nodes['Geometry'])

old_meta=read(old_place.with_name('conversion.json'))
old_hosts={info['node']:info for info in old_meta['meshes'] if info['node'] in {wall,proxy}}
old_keys={info['key'] for info in old_hosts.values()}
old_blobs={}
for (_,key,chunk),text in streamed_values(old_place,{'Geometry'},keys=old_keys):
    old_blobs.setdefault(key,{})[chunk]=text
import base64
old_blobs={key:base64.b64decode(''.join(v for _,v in sorted(chunks.items())),validate=True) for key,chunks in old_blobs.items()}


def with_cut(info, attrs, local, *, depth=.12):
    keep,points,_,_,area = clip(attrs,local,cut,depth_limit=depth)
    if not len(points):
        return None,None,area
    types=['<f4','<f4','<f4','u1'][:len(keep)]
    packed,counts=pack_corners(list(zip(keep,types,strict=True)))
    return {**info,'counts':counts,'faces':len(points)},packed,area


with TemporaryDirectory(prefix='.ground-photo-campus-v6-',dir=root) as scratch:
    candidate=Path(scratch)/'candidate'
    copytree(latest,candidate)
    place=once(candidate)
    prior_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    tree,nodes,value,meta=data(place)
    original_conversion=conversion.read_bytes()
    assert json.loads(original_conversion)=={'place':place.name,**meta}
    geom=nodes['Geometry']
    arrays=children_by_name(geom)
    host_slots={info['node']:index for index,info in enumerate(meta['meshes']) if info['node'] in {wall,proxy}}
    assert host_slots.keys()==old_hosts.keys()
    for node,index in host_slots.items():
        info=meta['meshes'][index]
        old=old_hosts[node]
        assert {k:v for k,v in info.items() if k!='key'}=={k:v for k,v in old.items() if k!='key'}
        assert _native_blob(arrays[info['key']])==old_blobs[old['key']]

    i=host_slots[wall]
    info=meta['meshes'][i]
    attrs=[x.astype(float) for x in geometry_columns(info,_native_blob(arrays[info['key']]))]
    local=frame.project(((attrs[0]+info['center'])*scale).reshape(-1,3)).reshape(-1,3,3)
    adjusted,blob,removed=with_cut(info,attrs,local)
    assert abs(removed-ref['native_visual_wall_removed_m2'])<.01
    geom.remove(arrays[info['key']]);put_bytes(geom,info['key'],blob)
    meta['meshes'][i]=adjusted

    for node,asset in asset_meshes.items():
        blob=_native_blob(study_arrays[asset['key']])
        if node==proxy:
            i=host_slots[node]
            key=meta['meshes'][i]['key']
            geom.remove(arrays[key]);put_bytes(geom,key,blob)
            meta['meshes'][i]={**asset,'key':key}
        else:
            key='wurster57-'+node
            assert key not in arrays
            put_bytes(geom,key,blob)
            meta['meshes'].append({**asset,'key':key})

    kit_info={info['node'][4:]:info for info in meta['meshes'] if info['node'].startswith('Kit-')}
    def layouts(value, payload):
        current=[]
        for row in payload:
            ident=row['id']
            station,y,depth=frame.project([row['xyz']])[0]
            if row['feature']!='w669491478' or not (low-3<station<high+3 and cut[2]-.8<y<cut[3]+.8 and abs(depth)<.3):
                current.append(row)
                continue
            template=kit_info[row['kit']]
            attrs=[a.astype(float) for a in geometry_columns(template,_native_blob(arrays[template['key']]))]
            dx,dz=row['along']; transform=np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
            factors=np.array([row.get(name,1) for name in ['widthScale','heightScale','depthScale']])
            attrs[0]=(((attrs[0]+template['center'])*scale)*factors)@transform.T+row['xyz']
            attrs[1]=(attrs[1]/factors)@transform.T
            attrs[1]/=np.linalg.norm(attrs[1],axis=2,keepdims=True)
            local=frame.project(attrs[0].reshape(-1,3)).reshape(-1,3,3)
            point=attrs[0].reshape(-1,3).mean(axis=0)/scale
            attrs[0]=attrs[0]/scale-point
            key=f'wurster57-trim-{ident}'
            info={**template,'key':key,'node':key,'center':point.tolist(),'walkable':False}
            kept,blob,area=with_cut(info,attrs,local,depth=.5)
            if area<.00002:
                current.append(row)
                continue
            suppressed.append(ident)
            if kept is not None:
                put_bytes(geom,key,blob)
                meta['meshes'].append(kept)
                retained[ident]=kept['faces']
        return current

    suppressed=[];retained={}
    first=_value(nodes['LocalFacadePlacements']); recipe=json.loads(first.text)
    recipe['modules']=layouts(first,recipe['modules']); first.text=json.dumps(recipe,separators=(',',':'))
    all_modules=list(recipe['modules'])
    for item in children_by_name(nodes['FacadeBatches']).values():
        part=_value(item); prior=json.loads(part.text); kept=layouts(part,prior); all_modules.extend(kept)
        if len(kept)!=len(prior): part.text=json.dumps(kept,separators=(',',':'))
    assert 3<=len(suppressed)<=8 and set(suppressed)>=set(ref['potential_stock_modules_to_suppress'])-{'trim-w669491478-0-2-base-0-6','trim-w669491478-0-2-base-2-0'}
    meta['triangles']=sum(info['faces'] for info in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    new_sha=_publish(place,tree,meta,conversion,original_conversion)
    reopened=read(conversion)
    embedded=json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))
    assert checksum(place)==new_sha and reopened=={'place':place.name,**embedded}
    assert embedded['triangles']==sum(info['faces'] for info in embedded['meshes'])
    report_path=candidate/'Generation evidence.json'; report=read(report_path)
    granite=report['campus_refinement']['hearst_mining_granite_material']['target']
    assert [i for i in embedded['meshes'] if i['node']==granite] == [i for i in json.loads(original_conversion)['meshes'] if i['node']==granite]
    assert any(i['node']==granite for i in embedded['meshes'])
    assert report['studio_places'][0]['sha256']==prior_sha
    report['studio_places'][0]['sha256']=new_sha
    counts=Counter(row['kit'] for row in all_modules)
    report['facade_modules']=len(all_modules)
    report['native_payload_counts']={'triangles':meta['triangles'],'mesh_parts':len(meta['meshes']),
        'procedural_modules':len(all_modules),'material_images':len(meta['images'])}
    report['facade_modules_by_kit']=dict(sorted(counts.items()))
    report['window_modules_by_kit']=dict(Counter(row['kit'] for row in all_modules if row['id'].startswith('facade-') and row['kit'] not in {'Entry','Storefront'}))
    report['recessed_facades']['recessed_modules']=sum(count for kit,count in counts.items() if kit.startswith('Inset-'))
    report['recessed_facades']['doorways']=sum(count for kit,count in counts.items() if kit.startswith('Inset-') and kit.endswith('Entry'))
    report['recessed_facades']['approach_aligned_doors']=sum('approachWay' in row for row in all_modules)
    report['campus_refinement']['bauer_wurster_west_vestibule']={**ref,'feature':'w669491478','input_place_sha256':prior_sha,'place_sha256':new_sha,
        'source_clipped_wall_area_m2':removed,'suppressed_native_placement_ids':sorted(suppressed),
        'retained_trim_fragments_faces':retained, 'mesh_triangles':{node:asset['faces'] for node,asset in asset_meshes.items() if node!=proxy}}
    report['photographed_building_overrides']+=1
    write_json(report_path,report)
    note=candidate/'Berkeley map and lidar build.md'
    text=note.read_text()
    old=read(latest/'Generation evidence.json')
    text=text.replace(f"{old['facade_modules']:,} supported facade modules",f"{len(all_modules):,} facade placements and {meta['triangles']:,} native mesh triangles")
    note.write_text(text)
    assert not out.exists()
    os.rename(candidate,out)
    print(json.dumps(dict(path=str(out/place.relative_to(candidate)),sha256=new_sha,input_sha256=prior_sha,triangles=meta['triangles'],facades=len(all_modules),suppressed=suppressed,retained=retained),indent=2))
