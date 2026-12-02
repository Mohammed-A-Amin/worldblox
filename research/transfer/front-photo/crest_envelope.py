"""Carve the upper edge of one shell to the plan outline measured on a repeated roof level."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import trimesh
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,box

from package import RoofAssembly,digest,frame,mesh_heights,verify,write_json
from roof_crest import upward
from setback_trial import set_mesh


def prism(poly,low,high):
    solid=trimesh.creation.extrude_polygon(poly,height=high-low)
    solid.apply_translation([0,0,low])
    return solid


def model(shell,primary,seq,layered=False):
    s,n,z=[primary[k] for k in ("st","side","z")]
    start,end=seq[0,0]-.55,seq[-1,0]+.55
    top=np.median(seq[:,2])
    near=(s>=start)&(s<=end)&(abs(n-np.median(seq[:,1]))<.85)&(abs(z-top)<1)
    bins=np.arange(top-1,top+1.01,.05)
    lo=bins[np.argmax(np.histogram(z[near],bins)[0])]
    top=float(np.median(z[near&(abs(z-lo-.025)<.08)]))
    edges=np.linspace(start,end,int((end-start)/.12)+1)
    mids=(edges[:-1]+edges[1:])/2
    outline=[]
    for x in mids:
        samples=n[(abs(s-x)<.10)&(abs(z-top)<(.38 if layered else .13))&(n>-.4)&(n<4.3)]
        outline.append(np.quantile(samples,.99 if layered else .95) if len(samples)>=3 else np.nan)
    valid=np.isfinite(outline)
    if valid.mean()<.95:
        raise ValueError("Upper plane has too little continuous survey coverage")
    front=median_filter(np.interp(mids,mids[valid],np.asarray(outline)[valid]),3)
    if layered:
        front+=.15
    mid_gap=np.interp(s,mids,front)
    below=(s>=start)&(s<=end)&(n>mid_gap+.20)&(n<mid_gap+1.2)&(z<top-1)&(z>top-6)
    heights=np.arange(top-6,top-1,.05)
    lo=heights[np.argmax(np.histogram(z[below],heights)[0])]
    floor=float(np.median(z[below&(abs(z-lo-.025)<.08)]))
    poly=Polygon([(mids[0],-.35),*zip(mids,front),(mids[-1],-.35)]).simplify(.045)
    target=prism(poly,floor-.2,top)
    tool=prism(box(mids[0],-.34,mids[-1],5.),floor,top+4)
    original=shell.copy()
    if not original.is_volume:
        original.merge_vertices()
    carved=trimesh.boolean.difference([original,tool],engine="manifold")
    targets=[carved,target]
    middle=None
    if layered:
        extra=(s>=start)&(s<=end)&(n>1.7)&(n<4.3)&(z>floor+.5)&(z<top-.5)
        bins=np.arange(floor+.5,top-.45,.05)
        mode=bins[np.argmax(np.histogram(z[extra],bins)[0])]
        middle=float(np.median(z[extra&(abs(z-mode-.025)<.085)]))
        edge=[]
        for station in mids:
            around=extra&(abs(s-station)<.24)&(abs(z-middle)<.15)
            edge.append(np.quantile(n[around],.95) if around.sum()>=3 else np.nan)
        good=np.isfinite(edge)
        if good.mean()>.5:
            sides=median_filter(np.interp(mids,mids[good],np.array(edge)[good]),3)
            # Only add the narrow band actually occupied by intermediate-level returns.
            strip=Polygon([*zip(mids,sides+.05),*zip(mids[::-1],(sides-.24)[::-1])]).simplify(.045)
            targets.append(prism(strip,floor-.1,middle))
    result=trimesh.boolean.union(targets,engine="manifold")
    if not result.is_volume:
        raise ValueError("Invalid roof edge")
    dist,idx=cKDTree(original.vertices).query(result.vertices)
    keep=dist<.0001
    result.vertices[keep]=original.vertices[idx[keep]]
    result.visual.vertex_colors=original.visual.vertex_colors[idx]
    return result,dict(top=top,lower=floor,middle=middle,span=[mids[0],mids[-1]],plane_bins=len(mids),supported=int(valid.sum()))


def score(old,new,data,model):
    s,n,z=[data[k] for k in ("st","side","z")]
    start,end=model["span"]
    zone=(s>=start)&(s<=end)&(n>=-.35)&(n<4.25)&(z>model["lower"]-.25)&(z<model["top"]+.6)
    xy=np.c_[s[zone],-n[zone]]
    baseline=mesh_heights(upward(old),xy)
    actual=mesh_heights(upward(new),xy)
    paired=np.isfinite(baseline)&np.isfinite(actual)
    errors=[abs(h[paired]-z[zone][paired]) for h in (baseline,actual)]
    return dict(all=int(zone.sum()),paired=int(sum(paired)),gained=int(sum(~np.isfinite(baseline)&np.isfinite(actual))),
                lost=int(sum(np.isfinite(baseline)&~np.isfinite(actual))),mae_m=[e.mean() for e in errors],
                p90_m=[np.quantile(e,.9) for e in errors],worse_25cm=int(sum(errors[1]>errors[0]+.25)))


def run(base,scans,prefix,feature,wall,cameras,out,layered=False):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    rows=json.loads(scans.read_bytes())["candidates"]
    row,=[r for r in rows if r["name"]==prefix.name and r["wall"]==wall]
    primary,older=[np.load(f"{prefix}-{i}-{wall}.npz") for i in (0,1)]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    host,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    tile,=[t for t in m["tiles"] if host.startswith(t["id"]+"_")]
    t,k=scene.graph[host]
    local=frame(primary)@trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])@t
    shell=scene.geometry[k].copy()
    shell.apply_transform(local)
    new,params=model(shell,primary,np.asarray(row["points"]),layered)
    report=dict(params=params,primary=score(shell,new,primary,params))
    new.apply_transform(np.linalg.inv(local))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        set_mesh(raw,host,new)
        raw.write(path)
    loaded=trimesh.load_scene(out/"campus.glb",process=False)
    actual=loaded.geometry[loaded.graph[host][1]].copy()
    actual.apply_transform(local)
    report["older_export"]=score(shell,actual,older,params)
    delta=len(new.faces)-len(shell.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+delta)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=delta
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(new.faces))
    src.setdefault("roof_edge_envelopes",{})[f"{feature}:{wall}"]=report
    for file,obj in (("manifest",m),("sources",src),("quality",q),("cameras",json.loads(cameras.read_bytes())),("envelope-grade",report)):
        write_json(out/(file+".json"),obj)
    verify(out)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","scans","prefix","feature","wall","cameras","out"):
        p.add_argument(k,type=int if k=="wall" else str if k=="feature" else Path)
    p.add_argument("--layered",action="store_true")
    run(**vars(p.parse_args()))
