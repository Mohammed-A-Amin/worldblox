"""Assign the exact adjacent Hearst granite maps and continuous UVs to the backing."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns, load_place, once, virtual_blobs
from inspect_native import HERE, ROOT, DONOR, TARGET
from native_hearst_mining_front import FEATURE
from worldblox.studio import put_bytes


SOURCE_SHA = "85db27c10e1c3d644bdb7c6ae4b4611f9eb8418724712238d20e8021158ead83"
PERIOD_UV = np.array([2.4,1.5])
EDGE_IDS = (FEATURE+"-e0009",FEATURE+"-e0010")
EXPECTED_MAPS = {"ColorMap","NormalMap","RoughnessMap","MetalnessMap"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def components(tree):
    storage=children_by_name(tree.getroot())["ReplicatedStorage"]
    return children_by_name(children_by_name(storage)["WorldbloxPreview"])


def read_blob(item):
    holder=ET.Element("Geometry")
    holder.append(item)
    blob,=virtual_blobs(holder).values()
    return blob


def planes(base,origin,scale,blob):
    levels=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]
    xyz,_,values=geometry_columns(base,blob)
    coords=(xyz+base["center"])*scale+origin
    face=np.cross(coords[:,1]-coords[:,0],coords[:,2]-coords[:,0])
    unit=face/np.maximum(np.linalg.norm(face,axis=1)[:,None],1e-15)
    phase_terms=[]
    affinity=[]
    for key in EDGE_IDS:
        edge=levels[key]
        at=np.asarray(edge["start"])
        along=np.asarray(edge["axis"])
        out=np.asarray(edge["outward"])
        delta=coords[:,:,[0,2]]-at
        s=delta@along
        d=delta@out
        seats=(abs(d).max(axis=1)<.016)&(unit[:,[0,2]]@out>.999)&(s.min(axis=1)>-.035)&(s.max(axis=1)<edge["length_m"]+.035)
        chosen=values[seats].reshape(-1,2)
        if len(chosen)<150:
            raise ValueError(f"Too few neighboring wall UV controls at {key}")
        intercept=float(np.mean(chosen[:,0]-s[seats].ravel()/PERIOD_UV[0]))
        phase_terms.append(float(at@along-PERIOD_UV[0]*intercept))
        affinity.append((key,along,out,coords[seats].reshape(-1,3),chosen))
    axis=np.array([row[1] for row in affinity])
    xz=np.linalg.solve(axis,phase_terms)
    heights=np.concatenate([params[3][:,1]+(params[4][:,1]-1)*PERIOD_UV[1] for params in affinity])
    phase=np.array([xz[0],heights.mean(),xz[1]])
    fit={}
    for key,along,out,positions,uv in affinity:
        inferred=np.c_[(positions[:,[0,2]]-xz)@along/PERIOD_UV[0],1-(positions[:,1]-phase[1])/PERIOD_UV[1]]
        residual=np.abs(inferred-uv)
        if residual.max()>.00001:
            raise ValueError("Adjacent Hearst texture phase differs from the material transplant assumption")
        fit[key]={"donor_triangles":len(positions)//3,"max_packed_uv_residual":float(residual.max())}
    return phase,np.array([r[2] for r in affinity]),fit


def target_uv(patch,origin,scale,blob,phase,wall_normals):
    xyz,normals,old_uv,colors=geometry_columns(patch,blob)
    points=(xyz+patch["center"])*scale+origin
    face=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    face=face/np.maximum(np.linalg.norm(face,axis=1)[:,None],1.e-15)
    cosine=face[:,[0,2]]@wall_normals.T
    closest=np.argmax(cosine,axis=1)
    on_face=cosine[np.arange(len(face)),closest]>.999999
    face[on_face,0]=wall_normals[closest[on_face],0]
    face[on_face,2]=wall_normals[closest[on_face],1]
    uv_x=np.c_[-face[:,2],np.zeros(len(face)),face[:,0]]
    norm=np.linalg.norm(uv_x,axis=1)
    uv_x[norm<1.e-8]=(1,0,0)
    uv_x[norm>=1.e-8]/=norm[norm>=1.e-8,None]
    relative=points-phase
    u=np.einsum("ijk,ik->ij",relative,uv_x)/PERIOD_UV[0]
    v=relative[:,:,1].copy()
    horizontal=abs(face[:,1])>.9
    v[horizontal]=relative[horizontal,:,2]
    corners=np.stack((u,1-v/PERIOD_UV[1]),axis=-1)
    if not np.isfinite(corners).all():
        raise ValueError("Hearst target UVs are not finite")
    return corners,{"tied_front_triangles_by_plane":[int(((closest==i)&on_face).sum()) for i in range(len(wall_normals))],
                    "native_projection_for_other_faces":int((~on_face).sum())}


def change_uv(row,raw,uv):
    p,n,t,c=row["counts"]
    bytes_pos_nrm=12*(p+n)
    bytes_tables=bytes_pos_nrm+8*t+4*c
    old_indices=np.frombuffer(raw,dtype="<u2",offset=bytes_tables).reshape(-1,3,4)
    table,assigned=np.unique(uv.reshape(-1,2).astype("<f4"),axis=0,return_inverse=True)
    updated=np.concatenate((old_indices[:,:,:2],assigned.reshape(-1,3,1).astype("<u2")),axis=2)
    return raw[:bytes_pos_nrm]+table.tobytes()+updated.astype("<u2").tobytes(),[p,n,len(table)]


def replace(source,destination):
    if destination.exists() or destination.resolve()==source.resolve():
        raise FileExistsError("Choose a new native copy for the Hearst material prototype")
    if digest(source)!=SOURCE_SHA:
        raise ValueError("Hearst transplant is calibrated against the exact V4 verified file")
    manifest=json.loads((ROOT/"Rebuilt/geometry/manifest.json").read_bytes())
    origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
    tree=ET.parse(source)
    nodes=components(tree)
    value=nodes["manifest"].find("Properties/string[@name='Value']")
    meta=json.loads(value.text)
    scale=meta["metersPerStud"]
    base,=[m for m in meta["meshes"] if m["node"]==DONOR]
    patch,=[m for m in meta["meshes"] if m["node"]==TARGET]
    if set(base["maps"])!=EXPECTED_MAPS or patch["maps"] or len(patch["counts"])!=4 or patch["faces"]!=56 or patch.get("walkable"):
        raise ValueError("The exact flat Hearst granite backing and neighboring donor are required")
    groups=children_by_name(nodes["Geometry"])
    original=read_blob(groups[patch["key"]])
    donor=read_blob(groups[base["key"]])
    phase,wall_normals,fit=planes(base,origin,scale,donor)
    uv,cases=target_uv(patch,origin,scale,original,phase,wall_normals)
    changed,counts=change_uv(patch,original,uv)
    new={**patch,"maps":base["maps"],"counts":counts}
    before=geometry_columns(patch,original)
    after=geometry_columns(new,changed)
    assert np.array_equal(before[0],after[0])
    assert np.array_equal(before[1],after[1])
    error=float(np.abs(uv-after[2]).max())
    meta["meshes"][meta["meshes"].index(patch)]=new
    nodes["Geometry"].remove(groups[patch["key"]])
    put_bytes(nodes["Geometry"],patch["key"],changed)
    value.text=json.dumps(meta,separators=(",",":"))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(prefix=".hearst-",suffix=".rbxlx",dir=destination.parent,delete=False) as scratch:
        temp=Path(scratch.name)
    try:
        tree.write(temp,encoding="utf-8",xml_declaration=True)
        reread=components(ET.parse(temp))
        table=json.loads(reread["manifest"].find("Properties/string[@name='Value']").text)
        assert table==meta
        current=read_blob(children_by_name(reread["Geometry"])[patch["key"]])
        assert current==changed
        os.link(temp,destination)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "source_place_sha256":SOURCE_SHA,"proof_place_sha256":digest(destination),
        "target":TARGET,"donor":DONOR,"target_triangles":patch["faces"],
        "source_packed_vertex_colors":np.unique(before[3].reshape(-1,4),axis=0).tolist(),
        "adopted_maps":base["maps"],"period_m":PERIOD_UV.tolist(),"shared_uv_origin_east_up_south_m":phase.tolist(),
        "native_phase_fit":fit,"target_uv_treatment":cases,"max_serialized_uv_error":error,
        "face_coordinates_bit_identical":True,"normal_faces_bit_identical":True,
        "before_target_blob_sha256":sha256(original).hexdigest(),"after_target_blob_sha256":sha256(changed).hexdigest(),
        "prototype_place":str(destination),
    }


if __name__=="__main__":
    destination=HERE/"proof-campus"/"Roblox Studio"/"Campus"/"Hearst Granite Material Proof.rbxlx"
    report=replace(once(ROOT),destination)
    scene_manifest=destination.parents[2]/"Rebuilt/geometry/manifest.json"
    scene_manifest.parent.mkdir(exist_ok=True,parents=True)
    scene_manifest.write_bytes((ROOT/"Rebuilt/geometry/manifest.json").read_bytes())
    (HERE/"packed-material-receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
