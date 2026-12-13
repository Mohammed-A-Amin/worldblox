"""Transfer scoped native mesh blocks from a checked place without rebuilding the campus."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import mmap
import os
from pathlib import Path
import re
import tempfile
from xml.sax.saxutils import escape, unescape

from benchmark_native import once, read
from surveyed_crossings import checksum
from worldblox.export import write_json


FOLDER = b'<Item class="Folder"><Properties><string name="Name">'
STRING = b'<Item class="StringValue"><Properties><string name="Name">'
NAME_END = b'</string>'
VALUE = b'<string name="Value">'
END = b'</Item>'


@contextmanager
def open_mapping(path):
    with Path(path).open('rb') as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as source:
        yield source


def exact_position(source, pattern, start=0, stop=None):
    location=source.find(pattern,start,len(source) if stop is None else stop)
    if location<0:
        raise ValueError(f'Missing native XML marker {pattern[:95]!r}')
    return location


def field(source, name, start=0):
    tag=STRING+name.encode()+NAME_END
    loc=exact_position(source,tag,start)+len(tag)
    if bytes(source[loc:loc+len(VALUE)])!=VALUE:
        raise ValueError(f'StringValue {name} has unexpected XML properties')
    loc+=len(VALUE)
    end=exact_position(source,NAME_END,loc)
    return loc,end,json.loads(unescape(source[loc:end].decode()))


def folder_body(source, name):
    tag=FOLDER+name.encode()+NAME_END+b'</Properties>'
    return exact_position(source,tag)+len(tag)


def packed_group(source, storage, key):
    start_of_folder=folder_body(source,storage)
    header=FOLDER+key.encode()+NAME_END+b'</Properties>'
    start=exact_position(source,header,start_of_folder)
    pos=start+len(header)
    children=0
    while source[pos:pos+len(STRING)]==STRING:
        child_end=exact_position(source,END,pos)+len(END)
        pos=child_end
        children+=1
    if children<1 or source[pos:pos+len(END)]!=END:
        raise ValueError(f'Malformed packed {storage} value {key}')
    return start,pos+len(END)


def group_bytes(source, storage, key):
    lo,hi=packed_group(source,storage,key)
    return source[lo:hi]


def serialized(data):
    return escape(json.dumps(data,separators=(',',':'),ensure_ascii=True,allow_nan=False)).encode()


def layout(mapping):
    config=field(mapping,'LocalFacadePlacements')
    first=folder_body(mapping,'FacadeBatches')
    batches=[]
    while mapping[first:first+len(STRING)]==STRING:
        name_pos=first+len(STRING)
        name_end=exact_position(mapping,NAME_END,name_pos)
        name=mapping[name_pos:name_end].decode()
        row_start,row_end,payload=field(mapping,name,first)
        batches.append((name,(row_start,row_end,payload)))
        first=exact_position(mapping,END,row_end)+len(END)
    return [('LocalFacadePlacements',config),*batches]


def index_layout(parts):
    table={}
    for group,(_,_,data) in parts:
        rows=data['modules'] if group=='LocalFacadePlacements' else data
        table.update({row['id']:(group,row) for row in rows})
    return table


def scoped_ids(old, patch, pattern):
    new=index_layout(layout(patch))
    changes={}
    for key in old.keys()|new.keys():
        before,after=old.get(key),new.get(key)
        if before==after:
            continue
        if not pattern or not re.search(pattern,key):
            raise ValueError(f'Replay contains an out-of-scope placement {key}')
        changes[key]=before,after
    return changes


def apply_layout(stage, changes):
    if not changes:
        return []
    groups=layout(stage)
    by_key=index_layout(groups)
    edits=[]
    replacements=defaultdict(dict)
    for key,(old,new) in changes.items():
        if old!=by_key.get(key):
            raise ValueError(f'Campus already changed placement {key}')
        if new:
            replacements[new[0]][key]=new[1]
    for name,(start,end,before) in groups:
        rows=before['modules'] if name=='LocalFacadePlacements' else before
        incoming=replacements.pop(name,{})
        updated=[]
        for row in rows:
            key=row['id']
            if key not in changes:
                updated.append(row)
            elif key in incoming:
                updated.append(incoming.pop(key))
        updated.extend(incoming.values())
        if updated!=rows:
            edits.append((start,end,serialized({**before,'modules':updated} if name=='LocalFacadePlacements' else updated)))
    if replacements:
        raise ValueError('Replay adds an unsupported new placement batch')
    return edits


def node_rows(metadata):
    rows={(row['node'],row['chunk']):row for row in metadata['meshes']}
    if len(rows)!=len(metadata['meshes']):
        raise ValueError('Native node and chunk identities are ambiguous')
    return rows


def additions(main, root, candidate, stage, baseline, patch, spec):
    old=node_rows(root)
    new=node_rows(candidate)
    scope=re.compile(spec['nodes'])
    current=node_rows(main)
    edits=[]
    new_arrays=[]
    new_images={}
    made=[]
    for identity in sorted(old.keys()|new.keys()):
        left,right=old.get(identity),new.get(identity)
        if not scope.search(identity[0]):
            if left!=right:
                raise ValueError(f'Replay unexpectedly alters mesh metadata for {identity}')
            continue
        if left is not None and right is not None:
            old_buffer=group_bytes(baseline,'Geometry',left['key'])
            new_buffer=group_bytes(patch,'Geometry',right['key'])
            if left==right and old_buffer==new_buffer:
                continue
        if left!=current.get(identity):
            raise ValueError(f'The combined place changed this building scope at {identity}')
        if left:
            key=left['key']
            a,b=packed_group(stage,'Geometry',key)
            original=stage[a:b]
            if original!=group_bytes(baseline,'Geometry',key):
                raise ValueError(f'The combined place has competing geometry for {identity}')
            main['meshes'].remove(left)
        else:
            key=f"{spec['key']}-{right['key']}"
            if any(row['key']==key for row in main['meshes']):
                raise ValueError(f'Generated key collides for {identity}')
        if right:
            incoming=group_bytes(patch,'Geometry',right['key'])
            if key!=right['key']:
                expected=FOLDER+right['key'].encode()+NAME_END
                if not incoming.startswith(expected):
                    raise ValueError('Native mesh group has an unexpected name')
                incoming=FOLDER+key.encode()+NAME_END+incoming[len(expected):]
            main['meshes'].append({**right,'key':key})
            for image in right['maps'].values():
                if image in main['images']:
                    if main['images'][image]!=candidate['images'][image]:
                        raise ValueError(f'Material image dimensions differ at {image}')
                else:
                    main['images'][image]=candidate['images'][image]
                    new_images[image]=group_bytes(patch,'Images',image)
        else:
            incoming=b''
        if left:
            edits.append((a,b,incoming))
        else:
            new_arrays.append(incoming)
        made.append({'node':identity[0],'chunk':identity[1],'faces_before':left['faces'] if left else None,
                     'faces_after':right['faces'] if right else None,'key':key})
    if not made:
        raise ValueError('Replay selects no changed building mesh')
    return edits,new_arrays,new_images,made


def write_with_edits(stage, path, edits):
    with path.open('wb') as output:
        position=0
        for a,b,replacement in sorted(edits,key=lambda item:(item[0],item[1])):
            if a<position:
                raise ValueError('Native XML replay overlaps an earlier change')
            for start in range(position,a,4<<20):
                output.write(stage[start:min(a,start+(4<<20))])
            output.write(replacement)
            position=b
        for start in range(position,len(stage),4<<20):
            output.write(stage[start:min(len(stage),start+(4<<20))])


def merge(build, specs):
    place=once(build)
    sidecar=place.with_name('conversion.json')
    origin_digest=checksum(place)
    result=[]
    with open_mapping(place) as stage, tempfile.TemporaryDirectory(prefix='.native-transfer-',dir=place.parent) as temp:
        mstart,mend,main=field(stage,'manifest')
        if read(sidecar)!={'place':place.name,**main} or main['metersPerStud']!=.28:
            raise ValueError('Staged place and conversion must have their original matched scale')
        geometry=[]
        images={}
        edits=[]
        layouts={}
        baselines={}
        for spec in specs:
            patch_path=Path(spec['patch'])
            actual=checksum(patch_path)
            if actual!=spec['patch_sha256']:
                raise ValueError(f'Worker receipt does not match {patch_path}')
            with open_mapping(spec['baseline']) as base, open_mapping(patch_path) as patch:
                key=spec['baseline']
                if key not in baselines:
                    baselines[key]=(field(base,'manifest')[2],index_layout(layout(base)))
                root,base_layout=baselines[key]
                new=field(patch,'manifest')[2]
                for guard in ('metersPerStud','bounds'):
                    if main[guard]!=root[guard] or main[guard]!=new[guard]:
                        raise ValueError('Native replay changes scale or geographic extent')
                delta=scoped_ids(base_layout,patch,spec.get('placements'))
                if layouts.keys()&delta.keys():
                    raise ValueError('Multiple workers propose the same placement edit')
                layouts.update(delta)
                upd,mesh,image,audit=additions(main,root,new,stage,base,patch,spec)
                edits.extend(upd)
                geometry.extend(mesh)
                images.update(image)
                print(f"Transferred {spec['key']}: {len(audit)} meshes, {len(delta)} placements", flush=True)
                result.append({'label':spec['key'],'worker_place_sha256':actual,'transferred_meshes':audit,
                               'placement_changes':len(delta)})
        main['triangles']=sum(row['faces'] for row in main['meshes'])
        if len(main['meshes'])!=len({row['key'] for row in main['meshes']}):
            raise ValueError('Combined mesh keys are not unique')
        edits.extend(apply_layout(stage,layouts))
        edits.append((mstart,mend,serialized(main)))
        for name,blocks in (('Geometry',geometry),('Images',images.values())):
            joined=b''.join(blocks)
            if joined:
                pos=folder_body(stage,name)
                edits.append((pos,pos,joined))
        candidate=Path(temp)/place.name
        write_with_edits(stage,candidate,edits)
        with open_mapping(candidate) as out:
            if field(out,'manifest')[2]!=main:
                raise ValueError('Native transfer readback has inconsistent metadata')
            for report in result:
                for row in report['transferred_meshes']:
                    if row['faces_after']:
                        packed_group(out,'Geometry',row['key'])
        next_sidecar=Path(temp)/sidecar.name
        write_json(next_sidecar,{'place':place.name,**main})
        output_sha=checksum(candidate)
        backup=sidecar.read_bytes()
        os.replace(next_sidecar,sidecar)
        try:
            os.replace(candidate,place)
        except OSError:
            sidecar.write_bytes(backup)
            raise
    return {'input_place_sha256':origin_digest,'place_sha256':output_sha,'transferred':result,
            'native_triangles':main['triangles']}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',type=Path)
    cli.add_argument('specs',type=Path)
    cli.add_argument('receipt',type=Path)
    args=cli.parse_args()
    write_json(args.receipt,merge(args.stage,read(args.specs)))
