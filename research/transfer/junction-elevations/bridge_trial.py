"""Replace two existing bridge solids and reconnect their approach at observed deck height."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString
from shapely.ops import substring

from deck import fit,ribbon,stair_profile,clipped_deck
from trial import digest
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json, PALETTE, MAX_TRIANGLES
from worldblox.verify import verify
from audit import read_heights
sys.path.append(str(Path(__file__).resolve().parent.parent/"world-feature-inventory"))
from package_hedges import append_mesh,RoofAssembly,set_mesh
sys.path.append(str(Path(__file__).resolve().parent.parent/"return-roofs"))
from returns_fit import extract


def run(base,out,bridge,stairs,approach,branch):
    manifest=json.loads((base/"manifest.json").read_bytes())
    grid=Grid(manifest["bounds_wsen"])
    _,sc,_=load_map(grid,Path(".cache/osm"));features={f.id:f for f in sc.features}
    selected=[features[k] for k in (bridge,stairs,approach,branch)]
    lines=[f.centerline for f in selected]
    if lines[0].coords[0]!=lines[1].coords[-1] or lines[0].coords[-1]!=lines[2].coords[-1]:
        raise ValueError("Trial requires connected deck, stair head and approach")
    lines[3]=substring(lines[3],0,9)
    domain=shapely.union_all(lines).buffer(2.5)
    surveys=[extract(grid,domain,name,classes=(0,1,2,6,8),point_source_ids=True) for name in
             ("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]
    origin=manifest["assembled_origin_east_up_south_m"]
    keys=[t for t in manifest["tiles"] if shapely.box(*t["bounds_east_south_m"]).contains(domain)]
    tile,=keys
    src=trimesh.load_scene(base/"campus.glb",process=False)
    owner=tile["id"];node,=[k for k in src.graph.nodes_geometry if k.startswith(owner+"_concrete_")]
    transform,g=src.graph[node];offset=np.array(origin)+transform[:3,3]
    old=src.geometry[g].copy();old.apply_translation(offset)
    all_parts=old.split(only_watertight=False);retain=[];removed=[]
    for part in all_parts:
        v=part.vertices
        hosts=[f for f in selected[:2] if shapely.intersects_xy(f.geometry.buffer(.02),v[:,0],v[:,2]).all()
               and abs(abs(part.volume)/f.geometry.area-.18)<.005]
        (removed if hosts else retain).append(part)
    if len(removed)!=2:raise ValueError("Expected two isolated prior bridge solids")
    paths=[];segments=[];report={};cameras=[]
    for i,(f,line) in enumerate(zip(selected,lines)):
        st,h=fit(line,surveys[0]);ss,eval_h=fit(line,surveys[1])
        if i==1:
            st,h=stair_profile(line,surveys[0],st,h)
        if i==2:
            # Use the observed road support at the low end, and the recovered deck at the high end.
            xy=shapely.get_coordinates(shapely.line_interpolate_point(line,st))
            prior=read_heights(base,xy,{"asphalt","ground"})
            h[0]=prior[0];h[-1]=paths[0][1][-1]
        if i==3:
            xy=shapely.get_coordinates(shapely.line_interpolate_point(line,st))
            prev=read_heights(base,xy,{"concrete","ground"})
            h=np.maximum(h,prev);h[-1]=prev[-1]
        width=f.geometry.area/f.centerline.length
        new=clipped_deck(f,st,h) if i==0 else ribbon(line,st,h,width,stairs=i==1)
        new.visual.vertex_colors=[*PALETTE[f.material],255]
        segments.append(new)
        paths.append((st,h))
        sample=np.linspace(.1,line.length-.1,int(line.length/.2))
        xy=shapely.get_coordinates(shapely.line_interpolate_point(line,sample))
        report[f.id]=dict(samples=len(sample),older_reference=np.interp(sample,ss,eval_h).tolist(),
                          xy=xy.tolist(),start_m=float(h[0]),end_m=float(h[-1]),
                          treads=len(h) if i==1 else None,length_m=line.length)
    candidate=trimesh.util.concatenate([*retain,*segments[:2]])
    candidate.apply_translation(-offset)
    assert candidate.is_volume and len(candidate.faces)<=MAX_TRIANGLES
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","cameras.json"))
    raw=RoofAssembly((base/"campus.glb").read_bytes());local=RoofAssembly((base/tile["glb"]).read_bytes())
    for obj in (raw,local):set_mesh(obj,node,candidate)
    for f,mesh in zip(selected[2:],segments[2:]):
        mesh.apply_translation(-offset)
        for obj in (raw,local):append_mesh(obj,owner+"_deck_approach_"+f.material+"_"+f.id,mesh,owner+"_ground")
    local.write(out/tile["glb"]);raw.write(out/"campus.glb")
    delta=len(candidate.faces)-len(old.faces)+sum(len(v.faces) for v in segments[2:])
    tile.update(sha256=digest(out/tile["glb"]),meshes=tile["meshes"]+2,triangles=tile["triangles"]+delta)
    manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    write_json(out/"manifest.json",manifest)
    sources=json.loads((base/"sources.json").read_bytes())
    sources["bridge_profile"]=dict(ids=[f.id for f in selected],base_sha256=digest(base/"campus.glb"),
                                   fit_sha256=digest(Path(__file__).with_name("deck.py")),package_sha256=digest(Path(__file__)))
    write_json(out/"sources.json",sources)
    quality=json.loads((base/"quality.json").read_bytes());quality["triangles"]+=delta;quality["mesh_count"]+=2
    write_json(out/"quality.json",quality);verify(out)
    layers={"ground","asphalt","concrete","pavers","brick"}
    all_xy=np.vstack([r["xy"] for r in report.values()])
    a,b=[read_heights(folder,all_xy,layers) for folder in (base,out)]
    at=0
    for key,r in report.items():
        n=r["samples"];reference=np.array(r.pop("older_reference"));xy=np.array(r.pop("xy"))
        aa,bb=a[at:at+n],b[at:at+n];at+=n
        r["older_mae_m"]=[float(np.mean(abs(y-reference))) for y in (aa,bb)]
        r["before_range_m"]=[float(aa.min()),float(aa.max())];r["after_range_m"]=[float(bb.min()),float(bb.max())]
        if key in (stairs,bridge):
            if key==stairs:
                vec=xy[-1]-xy[0];vec/=np.linalg.norm(vec)
                eye=xy[0]-vec*2-vec[::-1]*[-1,1]*2
                camera=dict(eye=([eye[0],bb[0]+1.65,eye[1]]-np.array(origin)).tolist(),
                            target=([xy[-1,0],bb[-1]-.25,xy[-1,1]]-np.array(origin)).tolist())
            else:
                eye=xy[-1]+[7,-5];aim=xy[int(n*.65)]
                camera=dict(eye=([eye[0],bb[-1]+1.65,eye[1]]-np.array(origin)).tolist(),
                            target=([aim[0],bb[int(n*.65)],aim[1]]-np.array(origin)).tolist())
            cameras.append(camera)
    write_json(out/"cameras.json",cameras);write_json(out/"bridge-grade.json",report);print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out"):p.add_argument(k,type=Path)
    for k in ("bridge","stairs","approach","branch"):p.add_argument(k)
    run(**vars(p.parse_args()))
