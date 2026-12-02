"""Fit junction pavement elevations and move its supporting terrain by the same field."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import box
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.route_constraints import rigid_route_footprint, supporting_posts
from worldblox.terrain import TerrainFaces
from worldblox.terrain_fit import fit_posts
from worldblox.verify import verify
from worldblox.export import write_json
sys.path.append(str(Path(__file__).resolve().parents[2]/"berkeley/roof-residuals"))
from assembly import RoofAssembly
from audit import read_heights


MATERIALS={"concrete","asphalt","pavers","brick","gravel","grass","paint_white","paint_yellow","dirt","sand"}


def digest(p):return sha256(p.read_bytes()).hexdigest()


def run(base,evidence,out):
    data=np.load(evidence)
    m=json.loads((base/"manifest.json").read_bytes());grid=Grid(m["bounds_wsen"])
    buildings,scene_map,_=load_map(grid,Path(".cache/osm"),building_passages=True)
    obstacles=[p for _,p,_ in buildings]
    obstacles.extend(f.geometry.buffer(1.5) for f in scene_map.features
                     if f.kind not in {"area","grove","road"} or f.material=="water" or f.tags.get("covered")=="yes")
    obstacle_index=shapely.STRtree(obstacles)
    origin=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    xy=data["probes"][:,1:3];paving=data["paving"];ground=data["terrain"];primary=data["primary"]
    near_ground=np.isfinite(paving)&(abs(paving-ground)<.20)
    valid=near_ground&np.isfinite(primary)&(abs(primary-paving)<.7)
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","cameras.json"))
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    changes={}
    for tile in m["tiles"]:
        w,n,e,s=bounds=tile["bounds_east_south_m"]
        mask=valid&(xy[:,0]>=w)&(xy[:,0]<=e)&(xy[:,1]>=n)&(xy[:,1]<=s)
        if not mask.any():continue
        raster=base/"terrain"/(tile["id"]+".npy");y=np.load(raster)
        delta=fit_posts(bounds,np.zeros_like(y),xy[mask],primary[mask]-paving[mask])
        x,z=np.meshgrid(np.linspace(w,e,y.shape[1]),np.linspace(n,s,y.shape[0]))
        area=box(*bounds)
        rigid=rigid_route_footprint(scene_map,bounds)
        blocked=shapely.union_all([rigid,*[obstacles[k] for k in obstacle_index.query(area,predicate="intersects")]])
        delta[supporting_posts(x,z,blocked)]=0
        delta=np.clip(delta,-.25,.25)
        delta[abs(delta)<.005]=0
        if not delta.any():continue
        changes[tile["id"]]=int(np.count_nonzero(delta))
        field=TerrainFaces(bounds,delta);old_ground=TerrainFaces(bounds,y)
        local=RoofAssembly((base/tile["glb"]).read_bytes())
        for node in local.nodes:
            land=node.endswith("_ground")
            suffix=node[len(tile["id"])+1:]
            if not land and re.sub(r"_\d+$","",suffix) not in MATERIALS:continue
            t,key=scene.graph[node]
            mesh=scene.geometry[key].copy();v=mesh.vertices
            coords=v[:,[0,2]]+t[:3,3][[0,2]]+origin[[0,2]]
            dy=field.height(coords)
            if not land:
                # Only eligible near-ground surfaces in a merged material batch follow the field.
                dy[abs(v[:,1]+t[1,3]+origin[1]-old_ground.height(coords))>.45]=0
            if not dy.any():continue
            v[:,1]+=dy
            for raw in (local,assembly):
                prim,=raw.tree["meshes"][raw.nodes[node]["mesh"]]["primitives"]
                raw._append_vec3(prim,"POSITION",v)
                if "NORMAL" in prim["attributes"]:raw._append_vec3(prim,"NORMAL",mesh.vertex_normals)
        local.write(out/tile["glb"]);tile["sha256"]=digest(out/tile["glb"])
        np.save(out/"terrain"/raster.name,y+delta)
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    write_json(out/"manifest.json",m)
    src=json.loads((base/"sources.json").read_bytes())
    src["junction_elevation_trial"]=dict(program=digest(Path(__file__)),observations=digest(evidence),
                                         base=digest(base/"campus.glb"),changed_posts=changes)
    write_json(out/"sources.json",src);verify(out)
    after=read_heights(out,xy,{"concrete","pavers","brick","asphalt","gravel"})
    terrain=read_heights(out,xy,{"ground"})
    before=np.fmax(paving,ground);top=np.fmax(after,terrain)
    moved=abs(top-before)>.01
    report=dict(junctions=len(np.unique(data["probes"][:,0])),probes=len(xy),changed_tiles=len(changes),
                changed_posts=sum(changes.values()),moved_probes=int(moved.sum()),groups={})
    for key in ("primary","older"):
        ref=data[key]
        eligible=near_ground&np.isfinite(ref)&np.isfinite(after)
        for label,selection in (("all",eligible),("moved",eligible&moved)):
            ids=np.flatnonzero(selection)
            if not len(ids):continue
            report["groups"][key+"_"+label]=dict(count=len(ids),junctions=len(np.unique(data["probes"][ids,0])),
                 mae_m=[float(np.mean(abs(surf[ids]-ref[ids]))) for surf in (before,top)],
                 p90_m=[float(np.quantile(abs(surf[ids]-ref[ids]),.9)) for surf in (before,top)])
    np.savez(out/"readback.npz",top=top,before=before,after_paving=after,after_ground=terrain)
    write_json(out/"junction-grade.json",report);print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","evidence","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.base,a.evidence,a.out)
