"""Attach the frozen Oxford canopy plane to the existing parking-side wall."""
import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import LineString, Polygon
import trimesh

from benchmark_native import children_by_name, geometry_columns
from check_oxford import (AREA, FIT, HERE, HOST, LENGTH, NODE, OLDER, ORIGIN,
                          OUTLINE, PROPOSAL, WALL, combine, depth_samples, metrics,
                          project_polygon, to_local, to_world, wall_sections, world_mesh)
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

HOSTS = {
    WALL:("c67065237f47e9e0d725ba8899b163f59495b3ce7903030c3dc05509909f74a5",
          [-2743.630015176082,57.09451607295445,-1378.917518017397],284),
    HOST:("3e248efb9a4efc05a3b1eb0c807047cc5599398b55ad7ece4108b48c7e119c42",
          [-2743.630015176082,58.20960657937185,-1378.917518017397],1264),
}
OUTLINE_SHA = "750d53e7f05f2cd29d57026b7bf7a4dfb6af97c2168fa745eb8215830075623e"
PLANE_SHA = "ac5c75042bcc4792c9c773a3ff49374118bebe80336294682e52ca3a938a1a03"
OLDER_SHA = "ad8e2560e7d34109c0d129ebd9c9f788f0d30dbef0537f3f372cf7ce166d513a"
THICKNESS = .09
WALL_SEAT = -.025


def sha_file(path):
    with path.open("rb") as data:
        return file_digest(data,"sha256").hexdigest()


def construct():
    for path,digest in ((OUTLINE,OUTLINE_SHA),(FIT,PLANE_SHA),(OLDER,OLDER_SHA)):
        if sha_file(path)!=digest:
            raise ValueError(f"Oxford frozen source differs: {path}")
    original=world_mesh()
    observed=shapely.transform(shapely.from_wkb(OUTLINE.read_bytes()),to_local)
    coordinates=shapely.get_coordinates(observed.exterior)
    start=.015
    end=min(LENGTH,observed.bounds[2])-.015
    xs=np.unique(np.r_[np.linspace(start,end,250),
                        coordinates[(coordinates[:,0]>start)&(coordinates[:,0]<end),0]])
    rear=np.array(depth_samples(observed,xs,"observed rear")["values"],dtype=float)[:,0]
    if not np.isfinite(rear).all() or not (rear.min()>.16 and rear.max()<1.05):
        raise ValueError("Oxford measured rear contour is incompatible with the native wall")
    band=Polygon([(start,WALL_SEAT),(end,WALL_SEAT),*zip(xs[::-1],(rear+.015)[::-1])])
    combined=observed.union(band).simplify(1e-5,preserve_topology=True)
    if (combined.geom_type!="Polygon" or not combined.is_valid or len(combined.interiors) or
        not 10.<combined.area-observed.area<18. or observed.difference(combined).area>.0001):
        raise ValueError("Oxford attachment unexpectedly changed the measured outer canopy")
    data=json.loads(FIT.read_text())
    plane=np.asarray(data["plane"])
    center=np.asarray(data["center"])
    mesh=trimesh.creation.extrude_polygon(combined,height=THICKNESS,engine="earcut")
    local=mesh.vertices.copy()
    xz=to_world(local[:,:2])
    z=(xz-center)@plane[:2]+plane[2]-THICKNESS+local[:,2]
    mesh.vertices=np.c_[xz[:,0],z,xz[:,1]]
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError(f"Oxford contacted slab must be one closed surface: {mesh.is_watertight=}, {mesh.is_winding_consistent=}, {mesh.volume=}, {len(mesh.faces)=}, {len(combined.exterior.coords)=}")
    mesh.visual.vertex_colors=np.asarray(original.visual.material.baseColorFactor,dtype=np.uint8)
    return mesh,original,observed,combined


def decode(e,refs):
    blob=read_mesh_blob(refs[e["key"]],e["key"])
    xyz=geometry_columns(e,blob)[0].astype(float)
    return blob,(xyz+e["center"])*.28+ORIGIN


def native_context(meta,refs,footprint):
    lo,hi=np.array(shapely.transform(footprint,to_world).bounds).reshape(2,2)
    surveyed=[]
    sidewalk=[]
    survey_wall={}
    for e in meta["meshes"]:
        if e["node"] in HOSTS:
            checksum,center,count=HOSTS[e["node"]]
            blob,xyz=decode(e,refs)
            if (sha256(blob).hexdigest()!=checksum or e["faces"]!=count or
                not np.allclose(e["center"],center,atol=1e-6,rtol=0)):
                raise ValueError(f"Oxford placement plane no longer matches {e['node']}")
            survey_wall[e["node"]]=xyz
        if not e["node"].startswith("r00_c00_") or e.get("collisionProxy"):
            continue
        _,xyz=decode(e,refs)
        xz=xyz[:,:,[0,2]]
        mask=((xz.min(axis=1)<=hi)&(xz.max(axis=1)>=lo)).all(axis=1)
        if not mask.any():
            continue
        surveyed.append(xyz[mask])
        if e["walkable"]:
            sidewalk.append(xyz[mask])
    if set(survey_wall)!=set(HOSTS) or not sidewalk:
        raise ValueError("Oxford host and original pavement side are required")
    return combine(surveyed),combine(sidewalk),survey_wall


def proof(new,original,measured,footprint,native,paving,hosts):
    old=np.load(OLDER)["points"]
    keep=shapely.contains_xy(measured,*to_local(old[:,:2]).T)
    probes=old[keep]
    if len(probes)!=240:
        raise ValueError("Oxford held-out points do not match the frozen reference")
    b=mesh_heights(native,probes[:,:2])
    o=np.fmax(b,mesh_heights(original,probes[:,:2]))
    a=np.fmax(b,mesh_heights(new,probes[:,:2]))
    np.testing.assert_allclose(o,a,atol=3e-5,rtol=0)
    contacts=np.linspace(.05,min(LENGTH,footprint.bounds[2])-.045,225)
    local_patch=project_polygon(new.triangles)
    y=float(new.bounds[:,1].mean())
    depth_proof={}
    for name,source in hosts.items():
        plane=wall_sections(source,y)
        wall=np.array(depth_samples(plane,contacts,name)["values"])
        roof=np.asarray(depth_samples(local_patch,contacts,"packed roof")["values"],dtype=float)
        penetration=wall[:,0].astype(float)-roof[:,0]
        if not np.isfinite(penetration).all() or (penetration<.015).any() or (penetration>.041).any():
            raise ValueError(f"Oxford canopy does not meet all tested wall stations on {name}")
        depth_proof[name]=[float(penetration.min()),float(penetration.max())]
    station,depth=np.meshgrid(
        np.arange(.1,min(LENGTH,footprint.bounds[2]),.15),
        np.arange(.08,footprint.bounds[3],.15))
    plan=np.c_[station.ravel(),depth.ravel()]
    plan=plan[shapely.contains_xy(footprint,*plan.T)]
    positions=to_world(plan)
    cover=mesh_heights(new,positions)-THICKNESS
    surface=mesh_heights(paving,positions)
    margin=cover-surface
    if not np.isfinite(margin).all() or float(margin.min())<2.2:
        raise ValueError("Oxford canopy interferes with the existing parking-side access")
    return dict(heldout_baseline=metrics(b,probes[:,2]),
                heldout_new=metrics(a,probes[:,2]),
                observed_top_height_delta_m=float(np.max(abs(o-a))),
                tested_wall_stations=len(contacts),penetration_m=depth_proof,
                walkable_ground_checks=len(margin),minimum_underside_clearance_m=float(margin.min()),
                measured_top_area_m2=float(measured.area),
                reconstructed_attachment_area_m2=float(footprint.area-measured.area),
                total_canopy_area_m2=float(footprint.area),rendered_triangles=len(new.faces))


def patch(source,destination):
    source,destination=map(Path,(source,destination))
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose a new Oxford candidate place path")
    mesh,observation,measured,footprint=construct()
    tree=ET.parse(source)
    nodes=payload(tree.getroot())
    value,meta,*_=read_payload(nodes)
    if meta["metersPerStud"]!=.28 or any(row["node"]==NODE for row in meta["meshes"]):
        raise ValueError("This native scene is not an unmodified Oxford target")
    refs=children_by_name(nodes["Geometry"])
    native,paving,hosts=native_context(meta,refs,footprint)
    initial=proof(mesh,observation,measured,footprint,native,paving,hosts)
    asset=mesh.copy().apply_translation(-ORIGIN)
    count=len(meta["meshes"])
    bounds=pack_node(np.eye(4),asset,{"vertex_colors":asset.visual.vertex_colors},np.zeros(3),.28,
                     nodes["Geometry"],nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=count+1 or len(bounds)!=1:
        raise ValueError("The Oxford roof did not fit one native display object")
    if (np.any(bounds[0][0]<np.array(meta["bounds"][0])) or
        np.any(bounds[0][1]>np.array(meta["bounds"][1]))):
        raise ValueError("The canopy extends beyond the previously rendered campus bounds")
    meta["meshes"][-1]["walkable"]=False
    meta["triangles"]+=len(mesh.faces)
    meta["sources"].append({"variant":"Oxford surveyed parking canopy","feature":"w109187426",
                            "mesh_sha256":PROPOSAL["mesh_sha256"],
                            "photo":PROPOSAL["source_links"][1],
                            "outline_sha256":OUTLINE_SHA,"plane_sha256":PLANE_SHA})
    value.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".oxford-",suffix=".rbxlx",dir=destination.parent,delete=False) as temp:
        pending=Path(temp.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,refs
        result=payload(ET.parse(pending).getroot())
        _,reopened,*_=read_payload(result)
        packed=next(item for item in reopened["meshes"] if item["node"]==NODE)
        if packed.get("walkable") or packed.get("collisionProxy") or packed["faces"]!=len(mesh.faces):
            raise ValueError("Unexpected Oxford collision role or native face count")
        refs=children_by_name(result["Geometry"])
        new_blob,xyz=decode(packed,refs)
        np.testing.assert_allclose(xyz,mesh.triangles,atol=2e-5,rtol=0)
        columns=geometry_columns(packed,new_blob)
        target_rgba=np.asarray(mesh.visual.vertex_colors[0],dtype="u1")
        np.testing.assert_array_equal(columns[3],np.broadcast_to(target_rgba,columns[3].shape))
        new=combine([xyz])
        verified=proof(new,observation,measured,footprint,native,paving,hosts)
        np.testing.assert_allclose(verified["minimum_underside_clearance_m"],
                                   initial["minimum_underside_clearance_m"],atol=2e-5,rtol=0)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source":str(source),"output":str(destination),"node":NODE,
            "native_buffer":packed["key"],"candidate_sha256":sha_file(destination),
            "walkable":False,"finish_rgba":target_rgba.tolist(),
            "canopy_thickness_m_estimated":THICKNESS,"verification":verified,
            "evidence_links":PROPOSAL["source_links"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--receipt",required=True,type=Path)
    cli_args=cli.parse_args()
    report=patch(cli_args.source,cli_args.output)
    cli_args.receipt.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
