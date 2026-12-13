"""Attribute visible Grinnell pixels to exact native geometry rows and survey heights."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import trimesh

from benchmark_native import geometry_columns,load_place,once
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
REVIEW=DETAIL/"v20-detail-review"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
CAMERA=json.loads((REVIEW/'cameras.json').read_text())['Grinnell Pathway']


def pixel_rays(pixels):
    eye, look=map(np.asarray,(CAMERA["eye"],CAMERA["target"]))
    front=look-eye; front/=np.linalg.norm(front)
    right=np.cross(front,[0,1,0]); right/=np.linalg.norm(right)
    up=np.cross(right,front)
    h=np.tan(np.deg2rad(CAMERA["fov"])/2)
    normalized_pixels=(pixels+.5)/(1350,800)*2-1
    return eye,front+normalized_pixels[:,0,None]*right*h*1350/800-normalized_pixels[:,1,None]*up*h


def authored_candidates(loaded):
    mesh,geom=[],[]
    for row in loaded[0]["meshes"]:
        node=row["node"]
        if row.get("collisionProxy") or not node.removeprefix("Collision-").startswith(("r03_c01_","r02_c01_","r03_c02_")):
            continue
        points,*_=geometry_columns(row,loaded[2][row["key"]])
        tri=(points.astype(float)+row["center"])*.28
        center=np.asarray(CAMERA["center"])[[0,2]]
        xz=tri[:,:,[0,2]]
        sel=((xz.min(axis=1)<center+32)&(xz.max(axis=1)>center-32)).all(axis=1)
        if sel.any():
            mesh.append(tri[sel])
            geom.extend((row["node"],row["key"],bool(row.get("walkable")),row["maps"]) for _ in tri[sel])
    cloud=np.concatenate(mesh).reshape(-1,3)
    return trimesh.Trimesh(cloud,np.arange(len(cloud)).reshape(-1,3),process=False),geom


def main():
    px=np.array([(x,y) for y in range(260,780,20) for x in range(365,815,15)])
    eye,directions=pixel_rays(px)
    for version in (18,20):
        source=once(DETAIL/f"ground-photo-campus-v{version}-verified")
        loaded=load_place(source)
        mesh,geom=authored_candidates(loaded)
        q,rs,ts=mesh.ray.intersects_location(np.tile(eye,(len(px),1)),directions,multiple_hits=True)
        order=np.argsort(np.linalg.norm(q-eye,axis=1))
        found={}
        for j in order:
            found.setdefault(rs[j],[]).append((geom[ts[j]][:3],(q[j]+ORIGIN).tolist()))
        report={}
        count=Counter()
        for idx,hits in sorted(found.items()):
            k=str(px[idx].tolist())
            report[k]=hits[:4]
            count[hits[0][0][0]]+=1
        print(version,count.most_common(16),flush=True)
        for p in ([480,500],[490,550],[450,620],[650,500],[580,700],[730,290],[480,760]):
            i=np.argmin(np.linalg.norm(px-p,axis=1))
            print(p,px[i],found.get(i,[])[:3],flush=True)
        (HERE/f"visible-rays-v{version}.json").write_text(json.dumps(report,indent=2)+"\n")
        suspect=set(k for k,_ in count.most_common(25))
        for row in loaded[0]["meshes"]:
            if row["node"] in suspect and not row["node"].endswith("_ground"):
                tri,*etc=geometry_columns(row,loaded[2][row["key"]])
                xyz=(tri+row["center"])*.28+ORIGIN
                print(row["node"],row["key"],row["faces"],row.get("walkable"),
                      xyz.min(axis=(0,1)).tolist(),xyz.max(axis=(0,1)).tolist(),
                      row["maps"],np.unique(etc[-1].reshape(-1,4),axis=0)[:4].tolist() if len(etc)==3 else None,flush=True)


if __name__=="__main__":
    main()
