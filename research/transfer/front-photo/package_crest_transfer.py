"""Fit flat-topped roof-edge projections from repeated survey clusters on another building."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh

from package import RoofAssembly,append_mesh,digest,frame,linear_colors,mesh_heights,verify,write_json
from roof_crest import upward
from stair_transfer import read_heights


def fit_boxes(data,seq,shell):
    x,n,z=[data[k] for k in ("st","side","z")]
    boxes=[]
    details=[]
    for station,normal,ref in seq:
        near=(abs(x-station)<.65)&(abs(n-normal)<.85)&(abs(z-ref)<.85)
        h=z[near]
        if len(h)<15:
            continue
        bins=np.arange(ref-.85,ref+.91,.06)
        freq=np.histogram(h,bins)[0]
        peak=np.argmax(freq)
        top=h[abs(h-(bins[peak]+.03))<.10]
        height=float(np.median(top))
        mask=near&(abs(z-height)<.10)
        if mask.sum()<14:
            continue
        left,right=np.quantile(x[mask],[.02,.98])
        back,front=np.quantile(n[mask],[.02,.98])
        if not .24<right-left<1 or front-back<.4:
            continue
        base=height-1.5
        # Require direct vertical or horizontal overlap with the existing host.
        probe=mesh_heights(upward(shell),np.array([[station,-back],[station,-normal],[station,-front]]))
        wall=mesh_heights(shell,np.array([[station,base],[station,base+.5]]))
        if not (np.any((probe>=base)&(probe<=height)) or np.any((wall>=back)&(wall<=front))):
            continue
        b=trimesh.creation.box(extents=[right-left,front-back,height-base])
        b.apply_translation([(left+right)/2,(back+front)/2,(height+base)/2])
        b.visual.vertex_colors=linear_colors([[154,151,139,255]])[0]
        boxes.append(b)
        details.append(dict(center=station,top=height,extent=[left,right,back,front],returns=int(mask.sum())))
    return boxes,details


def run(base,scan,folder,name,feature,out):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    host,=[node for node in scene.graph.nodes_geometry if "_"+feature+"_" in node and node.endswith("_building")]
    tile,=[t for t in m["tiles"] if host.startswith(t["id"]+"_")]
    t,k=scene.graph[host]
    origin=np.array(m["assembled_origin_east_up_south_m"])
    pose=trimesh.transformations.translation_matrix(origin)@t
    components=[]
    reports=[]
    checks=[]
    cameras=[]
    for row in json.loads(scan.read_bytes())["candidates"]:
        if row["name"]!=name:
            continue
        datasets=[np.load(folder/f"{name}-{i}-{row['wall']}.npz") for i in (0,1)]
        primary,older=datasets
        local=frame(primary)@pose
        shell=scene.geometry[k].copy()
        shell.apply_transform(local)
        seq=np.asarray(row["points"])
        boxes,records=fit_boxes(primary,seq,shell)
        if not boxes:
            continue
        merged=trimesh.util.concatenate(boxes)
        x,n,z=[older[key] for key in ("st","side","z")]
        zone=(x>=seq[:,0].min()-.65)&(x<=seq[:,0].max()+.65)&(abs(n-np.median(seq[:,1]))<1.0)&(abs(z-np.median(seq[:,2]))<1.0)
        probes=np.c_[x[zone],-n[zone]]
        before=mesh_heights(upward(shell),probes)
        after=np.fmax(before,mesh_heights(upward(merged),probes))
        checks.append((local,probes,before,z[zone],after))
        reports.append(dict(wall=row["wall"],fits=records))
        merged.apply_transform(np.linalg.inv(local))
        components.append(merged)
        if not cameras:
            a=primary["a"];d=primary["d"];v=primary["v"]
            target=a+seq[:,0].mean()*d+seq[:,1].mean()*v
            for side,dist in ((5,70),(25,38)):
                eye=target+side*d+dist*v
                ground=read_heights(base,eye[None,:],{"ground"})[0]
                cameras.append(dict(eye=([eye[0],ground+1.65,eye[1]]-origin).tolist(),
                                    target=([target[0],seq[:,2].mean()-5,target[1]]-origin).tolist()))
    mesh=trimesh.util.concatenate(components)
    node=tile["id"]+"_surveyed_crest_"+feature
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        append_mesh(raw,node,mesh,host)
        raw.write(path)
    loaded=trimesh.load_scene(out/"campus.glb",process=False)
    for record,(local,probes,before,truth,pred) in zip(reports,checks,strict=True):
        actual=loaded.geometry[loaded.graph[node][1]].copy()
        actual.apply_transform(local)
        top=np.fmax(before,mesh_heights(upward(actual),probes))
        paired=np.isfinite(before)&np.isfinite(top)
        record.update(reference=len(probes),paired=int(paired.sum()),added=int((~np.isfinite(before)&np.isfinite(top)).sum()),
                      mae_m=[float(abs(h[paired]-truth[paired]).mean()) for h in (before,top)],
                      changed=int((abs(top[paired]-before[paired])>.01).sum()))
    faces=len(mesh.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+faces,meshes=tile["meshes"]+1)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["mesh_count"]+=1
    q["triangles"]+=faces
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],faces)
    src["crest_transfer"]=dict(feature=feature,method="Flat return clusters; 1.5 m inferred attachment depth, estimated color.",walls=reports)
    for file,obj in (("sources",src),("manifest",m),("quality",q),("cameras",cameras),("crest-transfer-grade",reports)):
        write_json(out/(file+".json"),obj)
    verify(out)
    print([(r["wall"],len(r["fits"]),r["paired"],r["changed"],r["mae_m"]) for r in reports])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","scan","folder","name","feature","out"):
        p.add_argument(k,type=str if k in ("name","feature") else Path)
    run(**vars(p.parse_args()))
