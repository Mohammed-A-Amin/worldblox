"""Append the measured Davis west projection to an already packed native campus."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, virtual_blobs
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node


HOST = "r00_c05_w24024351_0_0_0_building"
WALL = HOST+"-wall-finish"
BAND = "r00_c05_w24024351_0_1_0_surveyed_wall_bands"
KIT = "Kit-Inset-StudioBay"
NODE = "r00_c05_davis_west_projection"
STOCK = {f"facade-w24024351-0-3-4-{row}" for row in range(1,5)}
STOCK_HASH = "0745db8a1c4e14ac371d23aa96d78d61f2d7cb99f60db933583b2b2fb23b1b16"
ASSET_HASH = "27cc085c5efe5f4f939ac9b9f79afcd3b891f8df9ecc41b5802d994a69e1acb1"
ORIGIN = np.array([783.0683062573597,57.,405.1282866519269])
DEPARTURE = np.array([735.8374262196256,90.59674251887681])
STATION = np.array([0.2837520711158151,0.9588976807446588])
OUTWARD = np.array([-0.9588976807446588,0.2837520711158151])
GUARDS = {
    WALL:("1c0b80a4a339072d9d13388d3ee58b4cd579ab8ffc917f65f5abd66e1ae76f51",
          (-55.634926053854926,214.0430586678641,-1096.3437431346717),662),
    "Collision-"+HOST:("703e8c3fc336d61b771be8d42ea908ac2d2eab0be5d0228bd4588c2520cebf50",
                       (-55.634926053854926,214.0430586678641,-1096.3437431346717),52),
    BAND:("35fa35ffe35cb56bb094e86ecdfb96b9f1a650995d4eaa02f8a4506d2401a596",
          (-48.97441353837815,220.81642150878906,-1086.215967124976),24),
    KIT:("4420002484e1f2a9d5a7df8b0709cabae0d398ad7bcb09859edf514fe68eb0ea",
         (0.,0.19464285714285712,0.13035714285714284),84),
}
SOURCES = {
    "official_ground_photo":"https://odac.berkeley.edu/wayfinding/campus-buildings/davis-hall",
    "primary_lidar":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
    "older_lidar":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
}


def state_digest(rows):
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def payload(root):
    storage=children_by_name(root)["ReplicatedStorage"]
    surface=children_by_name(storage)["WorldbloxPreview"]
    return children_by_name(surface)


def read_payload(nodes):
    manifest=nodes["manifest"].find("Properties/string[@name='Value']")
    recipe=nodes["LocalFacadePlacements"].find("Properties/string[@name='Value']")
    combined=json.loads(recipe.text)
    batches=[]
    if "FacadeBatches" in nodes:
        for _,bucket in sorted(children_by_name(nodes["FacadeBatches"]).items()):
            value=bucket.find("Properties/string[@name='Value']")
            batches.append((value,json.loads(value.text)))
    return manifest,json.loads(manifest.text),recipe,combined,batches


def all_placements(recipe,batches):
    return [*recipe["modules"],*(row for _,group in batches for row in group)]


def guard_hosts(meta,geometry):
    refs=children_by_name(geometry)
    guarded={}
    for name,(digest,center,count) in GUARDS.items():
        rows=[part for part in meta["meshes"] if part["node"]==name]
        if len(rows)!=1:
            raise ValueError(f"The frozen Davis host is missing or split differently at {name}")
        part=rows[0]
        key=part["key"]
        blob=read_mesh_blob(refs[key],key)
        if part["faces"]!=count or not np.allclose(part["center"],center,atol=.000001,rtol=0):
            raise ValueError(f"The frozen Davis geometry has moved at {name}")
        if sha256(blob).hexdigest()!=digest:
            raise ValueError(f"Davis existing wall, band, collider or kit differs at {name}")
        guarded[name]=(part,blob)
    return guarded


def read_mesh_blob(item, key):
    holder=ET.Element("Geometry")
    holder.append(item)
    return virtual_blobs(holder)[key]


def source_asset(path):
    if sha256(path.read_bytes()).hexdigest()!=ASSET_HASH:
        raise ValueError("Davis approach requires the frozen area 62 GLB")
    mesh=trimesh.load(path,force="mesh",process=False)
    if len(mesh.faces)!=12 or not mesh.is_volume or mesh.visual.kind!="vertex":
        raise ValueError("Davis central relief needs one closed opaque solid")
    return mesh


def wall_space():
    horizontal=ORIGIN[[0,2]]-DEPARTURE
    return np.array([[STATION[0],0,STATION[1],STATION@horizontal], [0,1,0,ORIGIN[1]],
                     [OUTWARD[0],0,OUTWARD[1],OUTWARD@horizontal], [0,0,0,1]])


def recess_cover(mesh, targets, kit):
    """Check the entire old window footprint lies in the closed projection at the wall."""
    wall=wall_space()
    shape=mesh.copy().apply_transform(wall)
    np.testing.assert_allclose(shape.bounds,[[14.25,108.75,2.88],[19.25,127.75,3.597]],atol=.00003,rtol=0)
    kit_info,kit_buffer=kit
    xyz=(geometry_columns(kit_info,kit_buffer)[0]+kit_info["center"])*.28
    ray_probes=[]
    margins=[]
    maximum_stock_depth=-np.inf
    for item in targets:
        x,z=item["along"]
        rotate=np.array([[x,0,-z],[0,1,0],[z,0,x]])
        scale=np.array([item.get(key,1.) for key in ("widthScale","heightScale","depthScale")])
        positioned=(xyz*scale)@rotate.T+item["xyz"]
        local=trimesh.transform_points(positioned.reshape(-1,3),wall)
        lo,hi=local.min(axis=0),local.max(axis=0)
        margin=min((lo[:2]-shape.bounds[0,:2]).min(),(shape.bounds[1,:2]-hi[:2]).min())
        if margin<.3:
            raise ValueError(f"Old Davis recess extends beyond the new opaque projection: {item['id']}")
        # The host wall line was measured directly from the native face triangles.
        if shape.bounds[0,2]>=min(2.9978081497728213-.00457573616152761*lo[0],
                                 2.9978081497728213-.00457573616152761*hi[0])-.01:
            raise ValueError("Davis relief does not seat behind the old window mouth")
        maximum_stock_depth=max(maximum_stock_depth,hi[2])
        if hi[2]>=shape.bounds[1,2]-.02:
            raise ValueError(f"Old Davis sash geometry would protrude through the new face: {item['id']}")
        margins.append(margin)
        xs=np.linspace(lo[0],hi[0],21)
        ys=np.linspace(lo[1],hi[1],21)
        ray_probes.extend((a,b) for a in xs for b in ys)
    swap=np.eye(4)[[0,2,1,3],:]
    depths=mesh_heights(shape.copy().apply_transform(swap),np.asarray(ray_probes))
    if not np.isfinite(depths).all() or np.max(abs(depths-3.597))>.00003:
        raise ValueError("Davis closed projection does not fully cover its intended slots")
    return {"window_mouth_probes":len(ray_probes),
            "smallest_window_to_projection_edge_m":float(min(margins)),
            "shade_in_front_of_sashes_m":float(3.597-maximum_stock_depth)}


def verify_stored(path,expected,retained_digest):
    tree=ET.parse(path)
    nodes=payload(tree.getroot())
    _,stats,_,recipe,batches=read_payload(nodes)
    original=guard_hosts(stats,nodes["Geometry"])
    if not original or state_digest(all_placements(recipe,batches))!=retained_digest:
        raise ValueError("Unrelated Davis placements changed when appending the projection")
    selected=[part for part in stats["meshes"] if part["node"]==NODE]
    if len(selected)!=1 or selected[0].get("walkable"):
        raise ValueError("Davis proof did not pack as one visual-only native object")
    part=selected[0]
    packed_group=children_by_name(nodes["Geometry"])[part["key"]]
    blob=read_mesh_blob(packed_group,part["key"])
    xyz=(geometry_columns(part,blob)[0]+part["center"])*stats["metersPerStud"]
    if xyz.shape!=expected.triangles.shape:
        raise ValueError("Davis serialized projection changed triangle count")
    endpoint=float(np.max(abs(xyz-expected.triangles)))
    if endpoint>.00003:
        raise ValueError("Davis serialized projection moved or changed triangle count")
    return {"rendered_triangles":len(xyz),"max_serialization_error_m":endpoint,"collidable":False}


def append_davis_west(source,destination,asset):
    """Create a new place with only the opaque projection and four retired recipes."""
    source,destination,asset=map(Path,(source,destination,asset))
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose a new destination for the patched Davis place")
    mesh=source_asset(asset)
    tree=ET.parse(source)
    nodes=payload(tree.getroot())
    value,meta,recipe_node,recipe,batches=read_payload(nodes)
    if meta["metersPerStud"]!=.28 or any(p["node"]==NODE for p in meta["meshes"]):
        raise ValueError("Davis requires the standard native scale and an unpatched place")
    original=guard_hosts(meta,nodes["Geometry"])
    placements=all_placements(recipe,batches)
    targets=sorted((item for item in placements if item["id"] in STOCK),key=lambda row:row["id"])
    if len(targets)!=4 or state_digest(targets)!=STOCK_HASH:
        raise ValueError("Exact Davis obsolete sash placement identity or geometry changed")
    coverage=recess_cover(mesh,targets,original[KIT])
    retained=[item for item in placements if item["id"] not in STOCK]
    recipe["modules"]=[item for item in recipe["modules"] if item["id"] not in STOCK]
    recipe_node.text=json.dumps(recipe,separators=(",",":"))
    for bucket,rows in batches:
        if any(item["id"] in STOCK for item in rows):
            bucket.text=json.dumps([item for item in rows if item["id"] not in STOCK],separators=(",",":"))
    count=len(meta["meshes"])
    previous_bounds=np.asarray(meta["bounds"])
    extents=pack_node(np.eye(4),mesh,{"vertex_colors":mesh.visual.vertex_colors},np.zeros(3),
                      .28,nodes["Geometry"],nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=count+1 or np.any(extents[0][0]<previous_bounds[0]) or np.any(extents[0][1]>previous_bounds[1]):
        raise ValueError("Davis append did not stay in the original native campus extent")
    meta["meshes"][-1]["walkable"]=False
    meta["sources"].append({"variant":"Davis measured west projection","sha256":ASSET_HASH,**SOURCES})
    meta["triangles"]+=len(mesh.faces)
    value.text=json.dumps(meta,separators=(",",":"))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(prefix=".davis-",suffix=".rbxlx",dir=destination.parent,delete=False) as temporary:
        pending=Path(temporary.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        serialized=verify_stored(pending,mesh,state_digest(retained))
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source_place":str(source),"patched_place":str(destination),"feature":"w24024351",
            "asset_sha256":ASSET_HASH,"retired_only":sorted(STOCK),"other_placements_retained":len(retained),
            "original_technical_nodes_verified":sorted(original),"opaque_window_cover":coverage,
            "packed_readback":serialized,"sources":SOURCES}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",dest="destination",type=Path,required=True)
    parser.add_argument("--asset",type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    result=append_davis_west(args.source,args.destination,args.asset)
    document=json.dumps(result,indent=2)+"\n"
    if args.receipt:
        args.receipt.write_text(document)
    print(document,end="")
