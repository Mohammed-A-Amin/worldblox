"""Replay only separate ceiling and post collision onto the published V19 connector."""
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

from benchmark_native import children_by_name, once
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_morrison_hertz_walk import HOST
from surveyed_crossings import checksum
from worldblox.studio import put_bytes

here=Path(__file__).resolve().parent
base=once(here.parents[1]/'ground-photo-campus-v19-verified')
out=here/'native-v19-split'
out.mkdir(exist_ok=True)
place=out/base.name
shutil.copy2(base,place)
conversion=place.with_name('conversion.json')
prior=base.with_name('conversion.json').read_bytes()
conversion.write_bytes(prior)
split=here/'native-split-preview'/place.name
first=here/'native-preview'/place.name
old_node=HOST+'_open_walk_collision'


def payload(root):
    storage=children_by_name(root)['ReplicatedStorage']
    return children_by_name(children_by_name(storage)['WorldbloxPreview'])


def rows(obj):
    meta=json.loads(_value(obj['manifest']).text)
    return meta,{row['node']:row for row in meta['meshes']}


tree=ET.parse(place)
main=payload(tree.getroot())
meta,current=rows(main)
first_payload=payload(ET.parse(first).getroot())
_,previous=rows(first_payload)
candidate=payload(ET.parse(split).getroot())
_,staged=rows(candidate)
main_arrays=children_by_name(main['Geometry'])
prior_arrays=children_by_name(first_payload['Geometry'])
candidate_arrays=children_by_name(candidate['Geometry'])
if json.loads(prior)!={'place':place.name,**meta}:
    raise ValueError('V19 native sidecar mismatch')
for name in (HOST+'_open_walk_roof',HOST+'_open_walk_timber',old_node):
    before,after=previous[name],current[name]
    if {k:v for k,v in before.items() if k!='key'}!={k:v for k,v in after.items() if k!='key'}:
        raise ValueError(f'V19 connector manifest altered source geometry: {name}')
    if _native_blob(prior_arrays[before['key']])!=_native_blob(main_arrays[after['key']]):
        raise ValueError(f'V19 connector payload altered source geometry: {name}')
new_names=[name for name in staged if name.startswith(HOST+'_open_walk_') and name.endswith('_collision') and name!=old_node]
if len(new_names)!=11 or set(new_names)&current.keys():
    raise ValueError('Walkway requires one verified ceiling and ten verified independent post proxies')
meta['meshes'].remove(current[old_node])
main['Geometry'].remove(main_arrays[current[old_node]['key']])
for name in new_names:
    row=staged[name]
    raw=_native_blob(candidate_arrays[row['key']])
    if row['key'] in main_arrays or not (row.get('collisionProxy') and row['walkable']):
        raise ValueError(f'Invalid V19 post or ceiling proxy: {name}')
    _verify_mesh(row,raw,meta)
    put_bytes(main['Geometry'],row['key'],raw)
    meta['meshes'].append(row)
if sum(row['faces'] for row in meta['meshes'])!=meta['triangles']:
    raise ValueError('The split should preserve the V19 triangle budget')
_value(main['manifest']).text=json.dumps(meta,separators=(',',':'),allow_nan=False)
digest=_publish(place,tree,meta,conversion,prior)
spec={'baseline':str(base),'patch':str(place),'patch_sha256':digest,
      'key':'morrison-hertz-independent-post-collision',
      'nodes':'^(?:'+'|'.join(map(re.escape,[old_node,*new_names]))+')$'}
(out/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
metrics={'source_summary_sha256':checksum(split),'based_on_v19_sha256':checksum(base),
        'packed_walkway_collision_parts':len(new_names),'visual_bytes_preserved':True,
        'retained_triangle_count':meta['triangles']}
(out/'receipt.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(spec,indent=2))
