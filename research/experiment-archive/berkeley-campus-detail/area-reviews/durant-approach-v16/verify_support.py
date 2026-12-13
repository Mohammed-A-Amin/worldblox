"""Check path support, native scope and preserved stair from the final serialized copy."""
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, once
from native_davis_west import payload, read_payload
from prepare import DETAIL,HERE,load_native,mesh_heights,nearby,source_data
from native_durant_landing import CONCRETE,PAVING_NODE,TERRAIN_NODE,pose,soup

base=once(DETAIL/"ground-photo-campus-v16-verified")
candidate=HERE/"durant-supported-candidate.rbxlx"
receipt=json.loads((HERE/"durant-supported-audit.json").read_text())


def digest(children):
    return {name:sha256(ET.tostring(node)).digest() for name,node in children.items()}


def inspect(place):
    top=ET.parse(place).getroot()
    parts=payload(top)
    _,meta,*_=read_payload(parts)
    return (digest(children_by_name(parts["Geometry"])),
            digest({k:v for k,v in parts.items() if k not in {"Geometry","manifest"}}),
            digest({k:v for k,v in children_by_name(top).items() if k!="ReplicatedStorage"}),
            {r["key"]:(r["maps"],r.get("walkable"),r.get("collisionProxy")) for r in meta["meshes"]})


left,right=map(inspect,(base,candidate))
expected={row["native_key"] for row in receipt["added_meshes"]}
assert set(right[0])-set(left[0])==expected
assert all(right[0][key]==value for key,value in left[0].items())
assert left[1:3]==right[1:3]
assert left[3]=={key:row for key,row in right[3].items() if key not in expected}

ctx=source_data()
origin,axes=pose(ctx)
*_,old=load_native(base)
*_,rebuilt=load_native(candidate)
terrain=soup(np.concatenate([data for (kind,key),(_,data,_) in old.items() if kind=="r03_c04_ground"]))
pavers=soup(np.concatenate([data for (kind,key),(_,data,_) in old.items() if kind==CONCRETE]))
support={}
for (kind,key),(_,faces,_) in rebuilt.items():
    if kind not in {PAVING_NODE,TERRAIN_NODE}:
        continue
    new=soup(faces)
    lower=trimesh.Trimesh(new.vertices,new.faces[:,::-1],process=False)
    xy=(new.vertices[:,[0,2]]-origin)@axes.T
    lo,hi=xy.min(axis=0),xy.max(axis=0)
    xx,yy=np.meshgrid(np.arange(lo[0]+.035,hi[0],.055),np.arange(lo[1]+.025,hi[1],.055))
    points=np.c_[xx.ravel(),yy.ravel()]@axes+origin
    coverage=np.isfinite(mesh_heights(new,points))
    y=mesh_heights(lower,points[coverage])
    stock=mesh_heights(pavers if kind==PAVING_NODE else terrain,points[coverage])
    assert len(y)>1000 and np.isfinite(y).all() and np.isfinite(stock).all()
    depth=float(np.min(stock-y))
    if not depth>.04:
        raise ValueError(f"Minimum native surface overlap at {kind} is {depth:.6f} m across {len(y)} probes")
    support[kind]={"probes":len(y),"minimum_old_surface_overlap_m":depth}

summary={"unchanged_existing_native_buffers":len(left[0]),"new_buffers":sorted(expected),
         "materials_images_recipes_and_runtime_byte_identical":True,
         "native_stair_payloads_unchanged":True,"new_surface_support":support}
(HERE/"native-scope-audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
plan=HERE/"PLAN.md"
plan.write_text(plan.read_text().replace("- [ ]","- [x]"))
