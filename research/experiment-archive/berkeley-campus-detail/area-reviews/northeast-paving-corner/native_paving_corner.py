"""Fit the documented northeast pavement wedge to current native paving."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import shapely
from shapely import Point
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from benchmark_native import children_by_name, geometry_columns
from check_corner import (JOINT, NODE, ORIGIN, SCALE, input_data, jumps, packed,
                          separate, sha, soup)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

DONOR="r00_c07_asphalt_0"
DONOR_SHA="ca32d935777160bf580932b9e92ed322808ab399ae25d25cd4f462e1bcdb3192"


def outline(mesh):
    top=mesh.triangles[mesh.face_normals[:,1]>.2][:,:,[0,2]]
    return shapely.union_all(shapely.polygons(top),grid_size=1e-7)


def model(existing,terrain,archive,attrs):
    center=Point(JOINT)
    scope=center.buffer(2.5)
    pavement=outline(existing).intersection(scope)
    source=outline(archive)
    if abs(source.area-.11023343207489233)>.000004:
        raise ValueError("Northeast reference pavement area differs")
    remains=source.difference(pavement)
    if remains.area<.108:
        raise ValueError("Northeast source footprint is already paved")
    closed=pavement.buffer(.2).buffer(-.2).difference(pavement)
    expected=[p for p in shapely.get_parts(closed) if p.area>.002 and p.distance(center)<.05]
    if len(expected)!=1 or not .10<expected[0].area<.12 or expected[0].intersects(scope.boundary):
        raise ValueError("Northeast current missing region no longer matches the documented wedge")
    area=expected[0].simplify(.0005,preserve_topology=True)
    if area.difference(source.buffer(.001)).area>.0001:
        raise ValueError("Northeast reconstruction extends past the frozen street evidence")
    grid=np.arange(-1.5,1.51,.06)
    stations=JOINT+np.c_[np.tile(grid,len(grid)),np.repeat(grid,len(grid))]
    local=stations[shapely.dwithin(shapely.points(stations),area,.20)]
    y=mesh_heights(existing,local)
    good=np.isfinite(y)
    xy=local[good]-JOINT
    pin=np.c_[xy,np.ones(len(xy))]
    plane=np.linalg.lstsq(pin,y[good],rcond=None)[0]
    residual=float(np.max(abs(pin@plane-y[good])))
    if len(pin)<100 or residual>.018:
        raise ValueError("Northeast surrounding paving cannot support a shared level")
    mesh=trimesh.creation.extrude_polygon(area,height=1.,engine="earcut")
    sample=mesh.vertices[:,:2]
    xy=sample-JOINT
    top=np.c_[xy,np.ones(len(xy))]@plane
    bottom=mesh_heights(terrain,sample)-.04
    if not np.isfinite(bottom).all() or not (top>bottom+.012).all():
        raise ValueError("Northeast paved surface cannot seat on the original support")
    depth=mesh.vertices[:,2]
    mesh.vertices=np.c_[sample[:,0],np.where(depth>.5,top,bottom),sample[:,1]]
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("Northeast cutoff does not define a closed paved volume")
    original,norms,uv=attrs[:3]
    selector=(norms[:,:,1]>.2).all(axis=1)
    control=np.c_[original[selector][:,:,[0,2]].reshape(-1,2),np.ones(3*selector.sum())]
    known=uv[selector].reshape(-1,2)
    uv_fit=np.linalg.lstsq(control,known,rcond=None)[0]
    if np.max(abs(control@uv_fit-known))>.00012:
        raise ValueError("Northeast asphalt donor texture phase differs")
    native_uv=np.c_[sample,np.ones(len(sample))]@uv_fit
    native_uv[:,1]=1-native_uv[:,1]
    mesh.visual=TextureVisuals(uv=native_uv,material=PBRMaterial())
    return mesh,area,{"fit_probes":len(pin),"fit_max_residual_m":residual,
                      "missing_area_confirmed_m2":float(remains.area)}


def verify(positions,paving,terrain,before,new,area):
    result=jumps(positions,paving,terrain,new)
    if not (-.034<before[0,0]<-.017 and abs(result[0,0])<.008):
        raise ValueError(f"Current corner drop was not removed: {before.tolist()}, {result.tolist()}")
    unchanged=np.ones(before.shape,dtype=bool)
    unchanged[0,0]=False
    np.testing.assert_allclose(result[unchanged],before[unchanged],rtol=0,atol=.0003)
    covered=np.isfinite(mesh_heights(paving,positions))
    reopened=covered|np.isfinite(mesh_heights(new,positions))
    if covered.sum()!=11 or not reopened.all():
        raise ValueError("Northeast paving lost other coverage")
    a,b,c,d=area.bounds
    xx,zz=np.meshgrid(np.arange(a+.013,c,.02),np.arange(b+.013,d,.02))
    grid=np.c_[xx.ravel(),zz.ravel()]
    probes=grid[shapely.contains_xy(area,*grid.T)]
    upside=mesh_heights(new,probes)
    low=mesh_heights(trimesh.Trimesh(new.vertices,new.faces[:,::-1],process=False),probes)
    support=mesh_heights(terrain,probes)-low
    if not np.isfinite(upside).all() or not np.isfinite(support).all() or support.min()<.03:
        raise ValueError(f"Northeast floor support differs: {len(probes)=}, {np.isfinite(upside).sum()=}, {np.isfinite(support).sum()=}, {np.nanmin(support)=}")
    return dict(before_gap_m=float(before[0,0]),after_gap_m=float(result[0,0]),
                original_paved_probes=int(covered.sum()),restored_paved_probes=int(reopened.sum()),
                unaffected_adjacent_comparison_stations=int(unchanged.sum()),
                local_support_probes=len(probes),minimum_floor_overlap_m=float(support.min()),
                new_area_m2=float(area.area))


def patch(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose a separate northeast trial output place")
    archive,positions,ref=input_data()
    tree,nodes,value,meta,refs,parts=packed(source)
    if any(e["node"]==NODE for e in meta["meshes"]):
        raise ValueError("Northeast asphalt wedge already exists in this place")
    paving,terrain=separate(parts)
    donor,raw,attrs=next(row for row in parts.values() if row[0]["node"]==DONOR)
    if sha256(raw).hexdigest()!=DONOR_SHA or not donor["maps"]:
        raise ValueError("Northeast current asphalt donor differs from the measured surface")
    mesh,area,proof=model(paving,terrain,archive,attrs)
    before=jumps(positions,paving,terrain)
    verify(positions,paving,terrain,before,mesh,area)
    item=mesh.copy().apply_translation(-ORIGIN)
    count=len(meta["meshes"])
    pack_node(np.eye(4),item,{},np.zeros(3),SCALE,nodes["Geometry"],nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=count+1:
        raise ValueError("Northeast wedge must be a single packed element")
    added=meta["meshes"][-1]
    added["maps"]=donor["maps"].copy()
    added["walkable"]=True
    meta["triangles"]+=len(mesh.faces)
    meta["sources"].append({"variant":"Northeast surveyed paved corner","archival_tile_sha256":ref["sha256"]})
    value.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".asphalt-corner-",suffix=".rbxlx",dir=destination.parent,delete=False) as pending:
        temp=Path(pending.name)
    try:
        tree.write(temp,encoding="utf-8",xml_declaration=True)
        del tree,nodes,refs
        _,_,_,end,refs,_=packed(temp)
        record=next(e for e in end["meshes"] if e["node"]==NODE)
        if not record.get("walkable") or record["maps"]!=donor["maps"]:
            raise ValueError("Northeast filled wedge failed its material and collision role")
        data=geometry_columns(record,read_mesh_blob(refs[record["key"]],record["key"]))
        coords=(data[0].astype(float)+record["center"])*SCALE+ORIGIN
        np.testing.assert_allclose(coords,mesh.triangles,atol=.000013,rtol=0)
        receipt=verify(positions,paving,terrain,before,soup(coords),area)
        os.link(temp,destination)
    finally:
        temp.unlink(missing_ok=True)
    return {"source":str(source),"output":str(destination),"replayed_source_sha256":sha(source),
            "output_sha256":sha(destination),"append_key":record["key"],"faces":len(mesh.faces),
            "node":NODE,"continuity":receipt,"surface_fit":proof}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--receipt",required=True,type=Path)
    args=cli.parse_args()
    result=patch(args.source,args.output)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
