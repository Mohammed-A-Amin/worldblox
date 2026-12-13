"""Retire the superseded Grinnell display deck and restore physical wood and asphalt."""
import argparse
from hashlib import sha256,file_digest
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from benchmark_native import geometry_columns,load_place,once
from inspect_wedge import DETAIL,HERE,ORIGIN
from native_davis_west import payload,read_payload
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import material_maps,pack_corners
from worldblox.architectural_materials import physical_material

sys.path.insert(0,str(HERE.parent/"west-creek-bridge-v18"))
from fit_deck import frame
from native_grinnell_crossing import frozen_surveys

GHOST="r03_c01_wood_10"
DECK="r03_c01_grinnell_w234529359_wood_9001"
TIES=["r03_c01_grinnell_tie_asphalt_9002","r03_c01_grinnell_tie_asphalt_9003"]
ASPHALT="r03_c01_asphalt_0"
EXPECTED={
    GHOST:"f3ab110a2e54abeaddff6a2d1191fd0adf0cc796bc5b8f74d34eb81c7021c66b",
    DECK:"b0d78c6b47147f00a2fd530028bdff5bf88dde6cb6437c0ef8e9d14c2e1664c5",
    TIES[0]:"c56ae05a07f83e6f671e1a7dfeb0aa16f501021553d5b17725078d940fe60524",
    TIES[1]:"1f2c2adddda62ee24152429af6c4c5c33aed6a0da068e5e03daf0f12e66865a7",
    ASPHALT:"02dc21ad035ff4188754f6a59d120866a3b70e552368e76ce41aa3447eb6e4b4",
}


def bounds_columns(row,blobs):
    points,norm,uv,*extra=geometry_columns(row,blobs[row["key"]])
    return ((points.astype(float)+row["center"])*.28+ORIGIN,norm,uv)


def local_material_uv(row,blobs):
    xyz,normal,uv=bounds_columns(row,blobs)
    top=(normal[:,:,1]>.4)
    planar=xyz[:,:,[0,2]][top]
    basis=np.c_[planar,np.ones(len(planar))]
    coords=uv[top]
    fit=np.linalg.lstsq(basis,coords,rcond=None)[0]
    if np.max(abs(basis@fit-coords))>.001:
        raise ValueError("The tile's asphalt UVs do not follow a consistent measured plane")
    return fit


def deck_material():
    source=physical_material("wood")
    grain=np.asarray(source.baseColorTexture,dtype=float)
    grain=grain.mean(axis=2)-grain.mean()
    y,x=np.indices(grain.shape)
    s=x/grain.shape[1]*4
    board=np.floor(s).astype(int)
    joint=np.minimum(s-board,board+1-s)
    fill=np.array([104,96,82],dtype=float)
    natural=grain*.46+np.sin(y*1.13+np.sin(x*.04))*.85
    weather=natural+np.array([-3.4,1.8,-1.2,2.7])[board]
    line=np.clip((.045-joint)/.045,0.,1.)*13
    rgb=np.rint(np.clip(fill[None,None]+(weather-line)[:,:,None],0,255)).astype("u1")
    return PBRMaterial(name="Grinnell weathered timber",baseColorTexture=Image.fromarray(rgb),
                       normalTexture=source.normalTexture,
                       metallicRoughnessTexture=source.metallicRoughnessTexture,
                       roughnessFactor=1,metallicFactor=1)


def deck_uv(xyz):
    _,origin,_,axis,across=frame()
    offsets=xyz[:,:,[0,2]]-origin
    return np.stack((offsets@axis/.76,1-(offsets@across/2.4)),axis=-1)


def retexture(row,raw,new_uv,maps):
    pos,norm,*_=geometry_columns(row,raw)
    packed,counts=pack_corners(((pos,"<f4"),(norm,"<f4"),(new_uv,"<f4")))
    return {**row,"maps":maps,"counts":counts},packed


def grade_ghost(original,new):
    _,ref,L,axis,across=frame()
    primary,older=frozen_surveys()
    answer={}
    for name,cloud in (("classified_2021",primary),("flight_2018",older)):
        s,o,h,c=cloud.T
        relevant=(s>6)&(s<L-.35)&(abs(o+.45)<.7)
        if name.endswith("2021"):
            relevant&=c==17
        else:
            relevant&=abs(h-(63.65+.030*s))<.28
        sample=cloud[relevant,:3]
        xy=ref+sample[:,0,None]*axis+sample[:,1,None]*across
        old=mesh_heights(original,xy)
        current=mesh_heights(new,xy)
        shared=np.isfinite(old)&np.isfinite(current)
        if shared.sum()<8:
            raise ValueError("The superseded deck lacks an independent geometric comparison")
        differences=np.abs(old[shared]-sample[shared,2])
        restored=np.abs(current[shared]-sample[shared,2])
        if restored.mean()>=.55*differences.mean():
            raise ValueError("The surviving visible deck is not closer to the surveyed surface")
        answer[name]={"common_controls":int(shared.sum()),"old_visible_mae_m":float(differences.mean()),
                      "surveyed_visible_mae_m":float(restored.mean()),
                      "median_ghost_height_above_surveyed_deck_m":float(np.median(old[shared]-current[shared]))}
    return answer


def as_mesh(points):
    xyz=points.reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def patch(source,destination):
    if destination.exists() or source.resolve()==destination.resolve():
        raise FileExistsError("The exact V20 source must be kept intact")
    base=load_place(source)
    meta,_,blobs,_,_=base
    index={row["node"]:row for row in meta["meshes"] if row["node"] in EXPECTED}
    if len(index)!=len(EXPECTED):
        raise ValueError("An exact Grinnell host is absent")
    for name,expected in EXPECTED.items():
        if sha256(blobs[index[name]["key"]]).hexdigest()!=expected:
            raise ValueError(f"Exact V20 geometry mismatched for {name}")
    if index[GHOST].get("walkable") or index[GHOST]["faces"]!=28 or not all(index[n].get("walkable") for n in [DECK,*TIES]):
        raise ValueError("Retire only the old noncolliding bridge")
    ghost=as_mesh(bounds_columns(index[GHOST],blobs)[0])
    measured=as_mesh(bounds_columns(index[DECK],blobs)[0])
    visual_proof=grade_ghost(ghost,measured)
    data=ET.parse(source)
    storage=payload(data.getroot())
    manifest,editable,*_=read_payload(storage)
    geometry=storage["Geometry"]
    by_key={e.findtext('Properties/string[@name="Name"]'):e for e in geometry.findall("Item")}
    deck_maps=material_maps(deck_material(),storage["Images"],editable)
    asphalt_maps=index[ASPHALT]["maps"]
    asphalt_uv=local_material_uv(index[ASPHALT],blobs)
    replacement={}
    for name in [DECK,*TIES]:
        row=index[name]
        xyz,_,_=bounds_columns(row,blobs)
        if name==DECK:
            uv,maps=deck_uv(xyz),deck_maps
        else:
            matrix=np.concatenate((xyz[:,:,[0,2]],np.ones(xyz.shape[:2]+(1,))),axis=-1)
            uv,maps=matrix@asphalt_uv,asphalt_maps
        bounded,packed=retexture(row,blobs[row["key"]],uv,maps)
        item=by_key[row["key"]]
        geometry.remove(item)
        put_bytes(geometry,row["key"],packed)
        replacement[name]=bounded
    geometry.remove(by_key[index[GHOST]["key"]])
    editable["meshes"]=[replacement.get(r["node"],r) for r in editable["meshes"] if r["node"]!=GHOST]
    editable["triangles"]=sum(r["faces"] for r in editable["meshes"])
    manifest.text=json.dumps(editable,separators=(",",":"))
    with NamedTemporaryFile(prefix=".grinnell-visual-",suffix=".rbxlx",dir=HERE,delete=False) as f:
        tmp=Path(f.name)
    try:
        data.write(tmp,encoding="utf-8",xml_declaration=True)
        del data,storage,geometry
        output=load_place(tmp)
        obj={(r["node"],r["chunk"]):r for r in output[0]["meshes"]}
        if (GHOST,index[GHOST]["chunk"]) in obj or index[GHOST]["key"] in output[2]:
            raise ValueError("The superseded mesh is still shipped")
        if base[1]!=output[1] or base[4]!=output[4] or any(v!=output[3][k] for k,v in base[3].items()):
            raise ValueError("Placement, runtime or existing material pack changed")
        for old in base[0]["meshes"]:
            name=old["node"]
            if name==GHOST:
                continue
            row=obj[name,old["chunk"]]
            if name in replacement:
                left=geometry_columns(old,blobs[old["key"]])
                right=geometry_columns(row,output[2][row["key"]])
                np.testing.assert_array_equal(left[0],right[0])
                np.testing.assert_array_equal(left[1],right[1])
                preserved=set(old)-{"maps","counts"}
                if any(row[k]!=old[k] for k in preserved):
                    raise ValueError("Visible material transfer altered walkability or mesh positioning")
            elif old!=row or blobs[old["key"]]!=output[2][row["key"]]:
                raise ValueError(f"Grinnell correction has an unscoped geometry difference in {name}")
        os.link(tmp,destination)
    finally:
        tmp.unlink(missing_ok=True)
    return {"source":str(source.resolve()),"source_sha256":sha(source),"output":str(destination.resolve()),
            "output_sha256":sha(destination),"removed_visual_mesh":GHOST,"removed_triangles":28,
            "material_only_changes":[DECK,*TIES],"walkable_xyz_and_normals_identical":True,
            "source_measurements":visual_proof,"ground_reference":"https://www.bridgeandtunnelclub.com/bigmap/outoftown/california/sanfrancisco/berkeley/uc-berkeley/04strawberrycreek.jpg",
            "material_context":"Mapped wood and documented wooden crossing. Muted weathering is approximate; retained geometric floor is survey-derived."}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=once(DETAIL/"ground-photo-campus-v20-verified"))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    note=patch(args.source,args.output)
    data={"baseline":note["source"],"patch":note["output"],"patch_sha256":note["output_sha256"],
          "key":"grinnell-single-surveyed-deck","nodes":r"^(?:"+"|".join(re.escape(n) for n in [GHOST,DECK,*TIES])+r")$"}
    (HERE/"grade.json").write_text(json.dumps(note,indent=2)+"\n")
    (HERE/"merge-spec.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(note,indent=2))
