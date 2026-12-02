"""Install a survey-aligned facade frame and separately identified inferred glazing in both campus exports."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import box

from package_ledges import RoofAssembly, append_mesh, digest, face_solid, verify, write_json, _world_mesh, mesh_heights


def members(edge, fit):
    sets={"concrete":[],"glazing":[],"frames":[],"guards":[]}
    a,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
    def add(group,x0,x1,y0,y1,depth,front,rgb,tilt=False):
        mesh,=face_solid(box(x0,y0,x1,y1),depth,front,edge,rgb)
        if tilt:
            station=(mesh.vertices[:,[0,2]]-o)@a
            mesh.vertices[:,[0,2]] += (station*fit["frontal_depth_slope"])[:,None]*n
        sets[group].append(mesh)
    concrete=[172,165,151]
    piers=fit["measured_column_centers_m"];half=fit["column_width_m"]/2
    ground,*tops=fit["levels_m"];face=fit["frontal_depth_offset"]
    for s,cap in zip(piers,fit["cap_heights_m"],strict=True):
        add("concrete",s-half,s+half,ground,cap,-.90,face,concrete,True)
    pitch=np.median(np.diff(tops))/2
    levels=sorted([*tops,*[(x+y)/2 for x,y in zip(tops,tops[1:])]])
    for a0,a1 in zip(piers,piers[1:]):
        left,right=a0+half,a1-half
        # The first elevated bay needs a physical slab beneath its guard.
        add("concrete",left,right,tops[0]-pitch-.28,tops[0]-pitch,-.9,face-.08,concrete,True)
        for y in levels:
            main=y in tops
            beam_depth=5.5*.3048 if main else .28
            add("concrete",left,right,y-beam_depth,y,-.90,face if main else face-.08,concrete,True)
            bottom=y-pitch+.1;upper=y-beam_depth
            add("glazing",left,right,bottom,upper,.004,.027,[72,86,93])
            for x in np.linspace(left,right,7)[1:-1]:
                add("frames",x-.027,x+.027,bottom,upper,.027,.085,[76,77,74])
            rail=bottom+.74*(upper-bottom)
            add("frames",left,right,rail-.029,rail+.029,.027,.085,[76,77,74])
            if main:
                # Photo shows an open rail on alternate levels. Section and spacing are inferred.
                floor=y-pitch
                add("guards",left,right,floor+.90,floor+.945,face-.16,face-.12,[112,113,106],True)
                for x in np.linspace(left+.10,right-.10,round((right-left)/.19)):
                    add("guards",x-.012,x+.012,floor,floor+.90,face-.155,face-.13,[112,113,106],True)
    return {k:trimesh.util.concatenate(v) for k,v in sets.items()}


def run(base,out):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    if digest(base/"campus.glb")!=m["assembly_sha256"]: raise ValueError("Changed base")
    key="w24024502-e0001"
    edge=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"][key]
    fit=json.loads(Path(__file__).with_name("latimer-frame.json").read_bytes())[key]
    parts=members(edge,fit)
    fid,=edge["members"];f,=[f for f in m["features"] if f["id"]==fid]
    tile,=[t for t in m["tiles"] if t["id"]==f["owner"]]
    origin=np.asarray(m["assembled_origin_east_up_south_m"])
    sc=trimesh.load_scene(base/"campus.glb",process=False)
    grounds=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if n.endswith("_ground")],origin)
    a,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
    cameras=[]
    for s,along,away,up in [(37,6,9,12),(39,4,9,4)]:
        aim=o+a*s;eye=aim+a*along+n*away
        h=mesh_heights(grounds,eye[None])[0]
        if not np.isfinite(h):raise ValueError("Missing camera ground")
        cameras.append(dict(eye=([eye[0],h+1.65,eye[1]]-origin).tolist(),
                            target=([aim[0],h+up,aim[1]]-origin).tolist()))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png"))
    for group,mesh in parts.items():
        if not mesh.is_volume:raise ValueError(group)
        mesh.apply_translation(-origin-np.array(tile["translation_in_assembled_m"]))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        for group,mesh in parts.items():
            append_mesh(raw,f"{tile['id']}_{fid}_north_{group}",mesh,tile["id"]+"_ground")
        raw.write(path)
    triangles=sum(len(mesh.faces) for mesh in parts.values())
    tile["triangles"]+=triangles;tile["meshes"]+=len(parts);tile["sha256"]=digest(out/tile["glb"])
    q["triangles"]+=triangles;q["mesh_count"]+=len(parts)
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],*(len(mesh.faces) for mesh in parts.values()))
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    src["latimer_frame"]=dict(edge=key,fit=fit,source="https://peer.berkeley.edu/sites/default/files/webr_peer-601_m._comerio_s._tobriner_and_a._fehrenkamp.pdf#page=43",
       estimated="Transparency appearance, glazing setback, mullion profiles, intermediate slabs and guards; no ground-floor doors.",
       triangles={k:len(v.faces) for k,v in parts.items()})
    for k,v in (("manifest",m),("quality",q),("sources",src),("cameras",cameras)):write_json(out/(k+".json"),v)
    verify(out)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
