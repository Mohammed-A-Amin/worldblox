"""Close exposed terminal tread undersides down to the adjacent modeled path."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from package_stairs import match, RoofAssembly, replace_mesh, digest
from worldblox.grid import Grid
from worldblox.mapdata import load_map,_stair_count
from worldblox.export import write_json
from worldblox.verify import verify


def run(base,screen,out):
    m,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","sources")]
    assert digest(base/"campus.glb")==m["assembly_sha256"]
    g=Grid(m["bounds_wsen"]);_,s,_=load_map(g,Path(".cache/osm"))
    fs={f.id:f for f in s.features}
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    origin=np.asarray(m["assembled_origin_east_up_south_m"])
    changes={};records=[];cache={}
    for r in screen:
        if not r["complete"] or max(r["join_deltas_m"])>=-.18: continue
        stair=fs[r["stair"]]; count=_stair_count(stair);index=0 if r["stair_end"]==0 else count-1
        tile=next((t for t in g.tiles() if t.polygon.covers(stair.geometry)),None)
        if tile is None: continue
        if stair.id not in cache:
            verts={}
            cache[stair.id]=(match(base,stair.id,tile.key,verts),verts)
        result,verts=cache[stair.id]
        tread=next((v for v in result["treads"] if v["tread"]==index),None)
        if tread is None:continue
        lanes=np.asarray(r["lane_heights_m"])
        if np.max(abs(lanes[:,4]-tread["top_m"]))>.02:continue
        target=lanes[:,5].min()-.025
        if target>=verts[index][:,1].min()-.01:continue
        n=tread["owner"];tf,key=scene.graph[n]; original=scene.geometry[key]
        offset=origin+tf[:3,3]
        distance,_=cKDTree(verts[index]-offset).query(original.vertices)
        low=(distance<.0001)&(original.vertices[:,1]+offset[1]<tread["top_m"]-.01)
        if not low.any():continue
        if n not in changes: changes[n]=original.copy()
        changes[n].vertices[low,1]=np.minimum(changes[n].vertices[low,1],target-offset[1])
        records.append(dict(stair=stair.id,path=r["path"],stair_end=r["stair_end"],path_end=r["path_end"],
                            offset_m=r["offset_m"],node=n,top_m=tread["top_m"],bottom_m=target,
                            path_lanes_m=lanes[:,5].tolist(),vertices=int(low.sum())))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png","screen.json"))
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    for t in m["tiles"]:
        parts={n:mesh for n,mesh in changes.items() if n.startswith(t["id"]+"_")}
        if not parts:continue
        path=out/t["glb"];raw=RoofAssembly(path.read_bytes())
        for n,mesh in parts.items():
            for target in (raw,assembly):replace_mesh(target,n,mesh)
        raw.write(path);t["sha256"]=digest(path)
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    src["terminal_riser_closures"]=records
    write_json(out/"manifest.json",m);write_json(out/"sources.json",src)
    verify(out)


if __name__=="__main__":
    base,screen,out=map(Path,sys.argv[1:]);run(base,json.loads(screen.read_bytes()),out)
