"""Select survey-discrepant wall sections using construction evidence and grade transferred meshes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

from terrace import refine
from flight import read_ground
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
sys.path.append(str(Path(__file__).resolve().parents[1]/"retaining-walls"))
from stations import stations


def run(base,out,divisions,lock_triangles,plazas=False):
    m=json.loads((base/"manifest.json").read_bytes())
    origin=np.array(m["assembled_origin_east_up_south_m"])
    grid=Grid(m["bounds_wsen"])
    buildings,scenery,_=load_map(grid,Path(".cache/osm"))
    survey=prepare_survey(grid,Path(".cache/worldblox"))
    routes=shapely.union_all([f.geometry for f in scenery.features if f.kind in {"steps","road","bridge"}])
    protected=shapely.union_all([routes,*[shape for _,shape,_ in buildings]])
    selection_guard=protected
    if plazas:
        areas=[f.geometry for f in scenery.features if f.kind=="area" and
               f.tags.get("highway") in {"pedestrian","footway","path","cycleway","steps"}]
        routes=shapely.union_all([routes,*areas])
        protected=shapely.union_all([protected,*areas])
    candidates=stations(base,grid)
    centers=np.array([r["center"] for r in candidates])
    normals=np.array([r["left"] for r in candidates])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    summary=[];out.mkdir(exist_ok=True,parents=True)
    for tile in grid.tiles():
        # Leave enough room for the whole local fit and avoid the original development site.
        if tile.key=="r02_c09":continue
        loc=np.where(shapely.intersects_xy(tile.polygon.buffer(-11),*centers.T))[0]
        if not len(loc):continue
        node=tile.key+"_ground";t,key=scene.graph[node];off=origin+t[:3,3]
        land=scene.geometry[key].copy();land.apply_translation(off)
        probes=centers[loc,None,:]+normals[loc,None,:]*np.array([-2,-1,0,1,2])[None,:,None]
        flat=probes.reshape(-1,2)
        heights=mesh_heights(land,flat).reshape(-1,5)
        obs=survey.observed_ground(*flat.T).reshape(-1,5)
        valid=np.isfinite(obs)&(shapely.distance(shapely.points(flat),selection_guard).reshape(-1,5)>1)
        score=np.where(valid,abs(obs-heights),0).sum(1)/np.maximum(1,valid.sum(1))
        score[valid.sum(1)<3]=0
        if score.max()<.18:continue
        best=np.argmax(score);i=loc[best];center=centers[i]
        bounds=(*center-10,*center+10)
        raw=read_ground(grid,bounds,"CA_AlamedaCo_3_2021")
        if len(raw)<15:continue
        mask=shapely.box(*bounds)
        guard=protected.intersection(mask)
        if guard.is_empty:guard=None
        result=refine(land,center[None],survey,5,False,False,raw,protected=guard,subdivisions=divisions,lock_triangles=lock_triangles)
        result.apply_translation(-off)
        path=out/(tile.key+".glb")
        result.export(path)
        actual=next(iter(trimesh.load_scene(path,process=False).geometry.values()))
        r=dict(tile=tile.key,way=candidates[i]["way"],center=center.tolist(),primary_selection_m=float(score[best]),
               valid_mesh=bool(actual.is_volume),extra_faces=len(actual.faces)-len(land.faces))
        # Gradings include the protected path and the surrounding unchanged annulus.
        axis=np.arange(-7,7.01,.25)
        xx,zz=np.meshgrid(axis,axis);xy=np.c_[xx.ravel(),zz.ravel()]+center
        on_path=shapely.intersects_xy(routes,*xy.T)
        if on_path.any():
            old=mesh_heights(land,xy[on_path])
            new=mesh_heights(actual,xy[on_path]-off[[0,2]])+off[1]
            delta=abs(old-new)
            r.update(path_samples=int(len(old)),path_max_m=float(np.max(delta)),
                     path_over_2cm=int((delta>.02).sum()))
        else:r.update(path_samples=0,path_over_2cm=0,path_max_m=0.)
        older=read_ground(grid,bounds,"USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
        sub=older[np.linalg.norm(older[:,:2]-center,axis=1)<=5]
        if len(sub):
            old=mesh_heights(land,sub[:,:2]);new=mesh_heights(actual,sub[:,:2]-off[[0,2]])+off[1]
            errors=abs(np.array([old,new])-sub[:,2])
            r.update(older_n=len(sub),older_mae=errors.mean(1).tolist(),older_p90=np.quantile(errors,.9,axis=1).tolist())
        summary.append(r)
        (out/"grade.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(tile.key,r.get("older_mae"),r["path_max_m"],r["valid_mesh"],flush=True)
    print("Completed",len(candidates),"wall stations;",len(summary),"transfers")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out"):p.add_argument(k,type=Path)
    p.add_argument("--divisions",type=int,default=4)
    p.add_argument("--lock-triangles",action="store_true")
    p.add_argument("--plazas",action="store_true")
    run(**vars(p.parse_args()))
