"""Diagnose registration using shaft-shoulder corners independently of opening pixels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from check_bays import (views, reg, rotation, scale, shift, poly, ground, crop_info, OUT, out,
                        base, candidate, base_ground, labels)
from worldblox.export import write_json

rectangle=np.array(poly.minimum_rotated_rectangle.exterior.coords)[:4]
shoulder=json.loads(Path("build/berkeley-clock-belfry/manifest.json").read_text())
shaft=next(p for f in shoulder["features"] for p in f["pieces"] if p.get("clock_tower_profile",{}).get("role")=="shaft")
xyz=np.column_stack((rectangle,np.full(4,ground+shaft["max_roof_elevation_m"]-base_ground)))
frames=(40,100,160,190,250,280)
def project(frame,points):
    local=((points-shift)@rotation.T)/scale
    film=np.column_stack((local,np.ones(len(local)))) @ views[frame].T
    return film[:,:2]/film[:,2,None]-np.array(crop_info(frame))

def guides():
    for frame in frames:
        left,top=crop_info(frame)
        # Saved controls use coordinates of this image (offset +250,+200 from original crop).
        im=Image.open(OUT/f"{frame:04d}.jpeg").crop((left-250,top-200,left+590,top+500))
        d=ImageDraw.Draw(im)
        for k,(x,y) in enumerate(project(frame,xyz)+[250,200]):
            d.ellipse((x-5,y-5,x+5,y+5),outline="red",width=2)
            d.text((x+5,y-12),str(k),fill="red",stroke_width=1,stroke_fill="white")
        for x in range(0,840,50):d.text((x,3),str(x),fill="yellow",stroke_width=1,stroke_fill="black")
        for y in range(50,700,50):d.text((3,y),str(y),fill="yellow",stroke_width=1,stroke_fill="black")
        im.save(out/f"corners-{frame}.jpg")

if __name__=="__main__":
    guides()

# Three visible corners of the projecting cornice ledge above the arch spandrels.
# Identify corners by orientation in the projected rectangle. Frame 280 is held out.
controls={
    100:{2:[120,312],1:[478,401],0:[588,151]},
    190:{1:[230,283],0:[550,389],3:[699,174]},
    280:{3:[72,278],2:[463,341],1:[621,207]},
    250:{1:[248,211],0:[411,310],3:[751,244]}
}
center_xy=xyz[:,:2].mean(axis=0)

def transform(points, parameters):
    dx,dy,dz,angle,logscale=parameters
    axis=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    out_points=points.copy()
    out_points[:,:2]=np.exp(logscale)*((points[:,:2]-center_xy)@axis.T)+center_xy+[dx,dy]
    out_points[:,2]+=dz
    return out_points

def residual(params, ids):
    rows=[]
    for frame in ids:
        pixels=project(frame,transform(xyz,params))+[250,200]
        rows.extend(pixels[k]-uv for k,uv in controls[frame].items())
    return np.asarray(rows)

def pixel_test(params, arch_mesh=None, frame_ids=None, extra_labels=None, solid_mesh=None):
    meshes=[]
    for original in (base if solid_mesh is None else solid_mesh,candidate if arch_mesh is None else arch_mesh):
        m=original.copy()
        v=m.vertices[:,[0,2,1]].copy()
        v[:,1]*=-1
        v=transform(v,params)
        v[:,1]*=-1
        m.vertices=v[:,[0,2,1]]
        meshes.append(m)
    results={}
    all_labels=dict(labels)
    # New view annotated after the transform was frozen. Use the wide crop coordinate convention.
    extra={"opening":[(500,433),(569,431),(638,420),(349,438)],"solid":[(539,475),(608,470),(460,450),(686,455)]}
    all_labels[250]={kind:[(x-250,y-200) for x,y in pts] for kind,pts in extra.items()}
    all_labels.update(extra_labels or {})
    for frame,classes in all_labels.items():
        if frame_ids is not None and frame not in frame_ids:
            continue
        P=views[frame]
        cam=scale*(-np.linalg.solve(P[:,:3],P[:,3])@rotation)+shift
        start=np.array([cam[0],cam[2]-ground+base_ground,-cam[1]])
        counts={}
        for cls,pixels in classes.items():
            opened=miss=0
            for px in pixels:
                d=np.linalg.solve(P[:,:3],np.r_[np.array(crop_info(frame))+px,1])@rotation
                d=d[[0,2,1]]*[1,1,-1]
                d/=np.linalg.norm(d)
                dist=[]
                for m in meshes:
                    hit,_,_=m.ray.intersects_location(start[None],d[None],multiple_hits=False)
                    dist.append(np.linalg.norm(hit[0]-start) if len(hit) else np.inf)
                if not np.isfinite(dist[0]):
                    miss+=1
                elif dist[1]-dist[0]>.6:
                    opened+=1
            counts[cls]=dict(opened=opened,missing=miss,total=len(pixels))
        results[frame]=counts
    return results

def evaluate_local():
    train=(100,190)
    params=least_squares(lambda p:residual(p,train).ravel(),np.zeros(5)).x
    results={}
    for name,p in (("original",np.zeros(5)),("ledge_aligned",params)):
        results[name]=dict(parameters=p.tolist(),corner_rmse_px={
            str(f):float(np.sqrt(np.mean(np.sum(residual(p,[f])**2,axis=1)))) for f in controls},
            opening_rays=pixel_test(p))
    write_json(Path(__file__).with_name("cornice-alignment.json"),dict(training_frames=train,test_frames=[280,250],
        controls=controls,results=results))
    print(results)

if __name__=="__main__":
    evaluate_local()
