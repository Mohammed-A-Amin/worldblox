"""Fit the outer ledge of an exported roof from the two adjacent LiDAR elevation levels."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from package import RoofAssembly,digest,frame,mesh_heights,verify,write_json
from roof_crest import upward
from setback_trial import set_mesh


def fit(primary,extent):
    x,n,z=[primary[k] for k in ("st","side","z")]
    samples=[]
    for center in np.linspace(*extent,16):
        area=(abs(x-center)<2)&(n>1.3)&(n<2.7)
        lower=area&(z>95.15)&(z<95.65)
        upper=area&(z>96.04)&(z<96.4)
        if lower.sum()<6 or upper.sum()<6:
            continue
        samples.append([center,(np.quantile(n[lower],.10)+np.quantile(n[upper],.90))/2,
                        np.median(z[lower]),np.median(z[upper]),np.quantile(n[upper],.05),np.quantile(n[upper],.99)])
    a=np.array(samples)
    if len(a)<8:
        raise ValueError("Insufficient support along paired levels")
    slope,intercept=np.polyfit(a[:,0],a[:,1],1)
    return dict(slope=slope,intercept=intercept,lower=np.median(a[:,2]),upper=np.median(a[:,3]),
                inner_line=np.polyfit(a[:,0],a[:,4],1).tolist(),outer_line=np.polyfit(a[:,0],a[:,5],1).tolist(),
                longitudinal_sections=len(a),extent=list(extent))


def cut(shell,model,cap):
    start,end=model["extent"]
    def edge(x):
        return np.polyval(model["outer_line"],x) if cap else model["intercept"]+model["slope"]*x
    outline=Polygon([(start,edge(start)),(end,edge(end)),(end,4.),(start,4.)])
    cutter=trimesh.creation.extrude_polygon(outline,height=5.)
    cutter.apply_translation([0,0,model["lower"]])
    original=shell.copy()
    original.merge_vertices()
    result=trimesh.boolean.difference([original,cutter],engine="manifold")
    if cap:
        inner=lambda x:np.polyval(model["inner_line"],x)
        strip=Polygon([(start,inner(start)),(end,inner(end)),(end,edge(end)),(start,edge(start))])
        raised=trimesh.creation.extrude_polygon(strip,height=model["upper"]-model["lower"]+.15)
        raised.apply_translation([0,0,model["lower"]-.15])
        result=trimesh.boolean.union([result,raised],engine="manifold")
    if not result.is_volume:
        raise ValueError("Roof ledge cut did not preserve the shell")
    distance,idx=cKDTree(original.vertices).query(result.vertices)
    close=distance<.0001
    result.vertices[close]=original.vertices[idx[close]]
    result.visual.vertex_colors=original.visual.vertex_colors[idx]
    return result


def grade(shell,new,finials,model,survey):
    x,n,z=[survey[k] for k in ("st","side","z")]
    a,b=model["extent"]
    within=(x>a)&(x<b)&(n>1.3)&(n<2.65)&(z>95.15)&(z<96.9)
    summary={}
    for label,mask in (("all",within),("lower",within&(z<95.65)),("upper",within&(z>96.04))):
        xy=np.c_[x[mask],-n[mask]]
        adornment=mesh_heights(upward(finials),xy)
        surfaces=[np.fmax(mesh_heights(upward(m),xy),adornment) for m in (shell,new)]
        ok=np.isfinite(surfaces).all(axis=0)
        errors=[abs(surface[ok]-z[mask][ok]) for surface in surfaces]
        summary[label]=dict(samples=int(ok.sum()),mae_m=[e.mean() for e in errors],
                            worse_by_10cm=int(sum(errors[1]-errors[0]>.1)))
    return summary


def run(base,prefix,out,cap=False):
    m,q,sources=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    feature=sources["registered_bays"]["measurements"]["feature"]
    host,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    tile,=[r for r in m["tiles"] if host.startswith(r["id"]+"_")]
    primary,older=[np.load(f"{prefix}-{i}-19.npz") for i in (0,1)]
    model=fit(primary,np.quantile(sources["roof_crest"]["grade"]["stations"],[0,1]))
    t,k=scene.graph[host]
    local=frame(primary)@trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])@t
    shell=scene.geometry[k].copy()
    shell.apply_transform(local)
    finials=scene.geometry[scene.graph[tile["id"]+"_parapet_ornaments"][1]].copy()
    finials.apply_transform(local)
    new=cut(shell,model,cap)
    report=dict(model=model,primary=grade(shell,new,finials,model,primary),older=grade(shell,new,finials,model,older))
    new.apply_transform(np.linalg.inv(local))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        set_mesh(raw,host,new)
        raw.write(path)
    # Grade the delivered shape after GLB float encoding and tile-frame conversion.
    loaded=trimesh.load_scene(out/"campus.glb",process=False)
    actual=loaded.geometry[loaded.graph[host][1]].copy()
    actual.apply_transform(local)
    report["older_export"]=grade(shell,actual,finials,model,older)
    delta=len(new.faces)-len(shell.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+delta)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=delta
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(new.faces))
    sources["parapet_ledge"]=report
    for file,obj in (("manifest",m),("quality",q),("sources",sources),("parapet-edge-grade",report)):
        write_json(out/(file+".json"),obj)
    verify(out)
    print(report["older_export"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","prefix","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--cap",action="store_true")
    run(**vars(p.parse_args()))
