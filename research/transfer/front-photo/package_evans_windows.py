"""Inset registered openings into survey-aligned wall bays and export physical frames."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from package import RoofAssembly,append_mesh,digest,frame,linear_colors,mesh_heights,verify,write_json
from setback_trial import set_mesh
from stair_transfer import read_heights


def block(x0,x1,n0,n1,z0,z1):
    return trimesh.creation.box(bounds=[[x0,n0,z0],[x1,n1,z1]])


def construct(shell,data):
    windows=data["windows"]
    blank=[]
    punches=[]
    inserts=[]
    for i,bay in enumerate(data["bays"]):
        local=[r for r in windows if r["bay"]==i]
        if not local:
            continue
        # Include only the width supported by fitted jambs and a small perimeter.
        left=min(r["left"] for r in local)-.12
        right=max(r["right"] for r in local)+.12
        low=min(r["low"] for r in local)-.18
        high=max(r["high"] for r in local)+.18
        n=bay["depth"]
        xs,zs=np.meshgrid(np.linspace(left,right,5),np.linspace(low,high,10))
        observed=mesh_heights(shell,np.c_[xs.ravel(),zs.ravel()])
        if not np.isfinite(observed).all():
            raise ValueError("Wall has missing support within registered bay")
        blank.append(block(left,right,min(n-.24,observed.min()-.15),n,low,high))
        punches.append(block(left,right,n, max(n+.3,observed.max()+1),low,high))
        for r in local:
            x,X,z,Z=[r[k] for k in ("left","right","low","high")]
            punches.append(block(x,X,n-.17,n+.3,z,Z))
            pane=block(x,X,n-.18,n-.145,z,Z)
            pane.visual.vertex_colors=linear_colors([[61,73,83,255]])[0]
            inserts.append(pane)
            thickness=.045
            bars=[(x,x+thickness,z,Z),(X-thickness,X,z,Z),(x+thickness,X-thickness,z,z+thickness),
                  (x+thickness,X-thickness,Z-thickness,Z)]
            if r["mullion"] is not None:
                c=r["mullion"]
                bars.append((c-thickness/2,c+thickness/2,z+thickness,Z-thickness))
            for a,b,c,d in bars:
                trim=block(a,b,n-.148,n-.065,c,d)
                trim.visual.vertex_colors=linear_colors([[87,89,87,255]])[0]
                inserts.append(trim)
    solid=trimesh.boolean.union([shell,*blank],engine="manifold")
    result=trimesh.boolean.difference([solid,*punches],engine="manifold")
    if not result.is_volume:
        raise ValueError("Window cuts produced invalid shell")
    result.visual.vertex_colors=shell.visual.vertex_colors[cKDTree(shell.vertices).query(result.vertices)[1]]
    return result,trimesh.util.concatenate(inserts)


def run(base,detection,prefix,out):
    data=json.loads(detection.read_bytes())
    wall=data.get("wall",3)
    if not data["windows"]:
        raise ValueError("No supported openings for this elevation")
    west=wall==2
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    host,=[n for n in scene.graph.nodes_geometry if "_r6411209_" in n and n.endswith("_building")]
    tile,=[row for row in m["tiles"] if host.startswith(row["id"]+"_")]
    primary,older=[np.load(f"{prefix}-{i}-{wall}.npz") for i in (0,1)]
    origin=np.array(m["assembled_origin_east_up_south_m"])
    t,k=scene.graph[host]
    local=frame(primary)@trimesh.transformations.translation_matrix(origin)@t
    shell=scene.geometry[k].copy()
    shell.apply_transform(local)
    new,inserts=construct(shell,data)
    new.apply_transform(np.linalg.inv(local))
    inserts.apply_transform(np.linalg.inv(local))
    node=tile["id"]+("_evans_west_windows" if west else "_evans_registered_windows")
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        set_mesh(raw,host,new)
        append_mesh(raw,node,inserts,host)
        raw.write(path)
    actual=trimesh.load_scene(out/"campus.glb",process=False)
    surfaces=[]
    for n in [host,node]:
        mesh=actual.geometry[actual.graph[n][1]].copy()
        mesh.apply_transform(local)
        surfaces.append(mesh)
    def hits(xy):
        return np.fmax(*(mesh_heights(s,xy) for s in surfaces))
    probes=[]
    depths=[]
    for r in data["windows"]:
        x,X,z,Z=[r[k] for k in ("left","right","low","high")]
        probes.extend([[x+(X-x)*.24,(z+Z)/2],[x+.02,(z+Z)/2]])
        depths.extend([r["depth"]-.145,r["depth"]-.065])
    np.testing.assert_allclose(hits(np.array(probes)),depths,rtol=0,atol=.0002)
    report={}
    for label,d in (("primary",primary),("older",older)):
        use=(d["z"]>=110)&(d["z"]<=144)
        xy=np.c_[d["st"][use],d["z"][use]]
        before,after=mesh_heights(shell,xy),hits(xy)
        mask=np.isfinite(before)&np.isfinite(after)
        err=[abs(a[mask]-d["side"][use][mask]) for a in (before,after)]
        report[label]=dict(rays=int(mask.sum()),changed=int(sum(abs(after[mask]-before[mask])>.01)),
                           mae_m=[v.mean() for v in err],p90_m=[np.quantile(v,.9) for v in err])
    faces=len(inserts.faces)+len(new.faces)-len(shell.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+faces,meshes=tile["meshes"]+1)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=faces
    q["mesh_count"]+=1
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(inserts.faces),len(new.faces))
    src["evans_west_window_survey" if west else "evans_window_survey"]=dict(feature="r6411209",wall=wall,registration=data["camera"],grade=report,
        author="Gabriel Classon",source="https://commons.wikimedia.org/wiki/File:Evans_Hall_from_Sather_Tower_(52081220749).jpg",
        license="https://creativecommons.org/licenses/by/2.0/",changes="Rectified photograph; image edges converted to geometric openings.",
        priors="Inset, frame section and neutral material colors are estimated.",windows=data["windows"],bays=data["bays"])
    if west:
        src["evans_west_window_survey"].update(author="Mizzlbrd",source="https://commons.wikimedia.org/wiki/File:Evans_hall_2.jpg",
            license="https://creativecommons.org/licenses/by-sa/4.0/")
    target=primary["a"]+17*primary["d"]+2*primary["v"]
    cams=[]
    for offset,distance,height in [(-4,50,127),(8,19,120)]:
        xy=target+distance*primary["v"]+offset*primary["d"]
        ground=read_heights(base,xy[None,:],{"ground"})[0]
        cams.append(dict(eye=([xy[0],ground+1.65,xy[1]]-origin).tolist(),target=([target[0],height,target[1]]-origin).tolist()))
    for file,obj in (("manifest",m),("quality",q),("sources",src),("cameras",cams),("evans-west-window-grade" if west else "evans-window-grade",report)):
        write_json(out/(file+".json"),obj)
    verify(out)
    print(len(probes),"depth probes passed;",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","detection","prefix","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
