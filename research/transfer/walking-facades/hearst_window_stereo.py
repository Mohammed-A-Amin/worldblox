"""Triangulate one framed opening and check its corners in a third street image."""
import gzip
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import pycolmap as pc
from shapely.geometry import Point
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def unit(v):return v/np.linalg.norm(v)


def run(root):
    models=[pc.Reconstruction(p) for p in (root/"sparse").iterdir() if p.is_dir()]
    keys=["332133633","332133635","332133637"]
    # Manually read four outside frame corners, clockwise starting upper left.
    observations=[
        ([665,238],3.9,[[118,109],[155,83],[165,250],[126,267]]),
        ([738,150],3.9,[[114,176],[179,131],[187,347],[121,382]]),
        ([860,85],3.,[[49,117],[142,53],[162,279],[60,328]])]
    pix=[(np.array(xy)+np.array(corners)/zoom)*(3072/1080) for xy,zoom,corners in observations]
    model=next((m for m in models if set(keys)<={i.name.split(".")[0] for i in m.images.values()}),None)
    if model is None:
        print("No common reconstruction for the three image controls");return
    ims={i.name.split(".")[0]:i for i in model.images.values()}
    images=[ims[k] for k in keys];cams=[model.camera(i.camera_id) for i in images]
    poses=[i.cam_from_world() for i in images]
    pts=cv2.triangulatePoints(poses[0].matrix(),poses[1].matrix(),cams[0].cam_from_img(pix[0]).T,cams[1].cam_from_img(pix[1]).T).T
    pts=pts[:,:3]/pts[:,3,None]
    predicted=[cam.img_from_cam(pose*pts) for cam,pose in zip(cams,poses)]
    errors=[np.linalg.norm(a-b,axis=1) for a,b in zip(predicted,pix)]
    grid=Grid();meta=json.load(gzip.open("research/berkeley/kartaview-camera-metadata.json.gz"))
    records=[dict(zip(meta["columns"],v)) for v in meta["rows"]]
    records=sorted((r for r in records if r["id"] in ims),key=lambda r:int(r["sequenceIndex"]))
    gps=np.array([grid.project(float(r["lng"]),float(r["lat"])) for r in records])
    centers=np.array([ims[r["id"]].projection_center() for r in records])
    up=unit(pts[0]+pts[1]-pts[2]-pts[3]);right=unit(pts[1]-pts[0]-up*(up@(pts[1]-pts[0])))
    basis=np.stack((right,np.cross(right,up)),axis=1);flat=centers@basis
    survey=prepare_survey(grid,Path(".cache/worldblox"));buildings,_,_=load_map(grid,Path(".cache/osm"))
    # Road interior returns below the vanishing point in at least two registered images.
    votes={}
    for im in ims.values():
        for pt in im.points2D:
            if pt.has_point3D() and .42<pt.xy[0]/3072<.60 and .80<pt.xy[1]/1728<.96:
                votes[pt.point3D_id]=votes.get(pt.point3D_id,0)+1
    road=np.array([model.points3D[k].xyz for k,n in votes.items() if n>=2])
    splits=[]
    for ix in [np.arange(len(gps)),np.arange(0,len(gps),2),np.arange(1,len(gps),2)]:
        a=flat[ix];b=gps[ix];u,s,v=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));d=np.sign(np.linalg.det(u@v))
        R=u@np.diag([1,d])@v;scale=(s[0]+d*s[1])/np.sum((a-a.mean(0))**2)
        def xy(q):return (q@basis-a.mean(0))@R*scale+b.mean(0)
        q=xy(pts);point=Point(q.mean(0));near=sorted((p.boundary.distance(point),k,t.get("addr:housenumber")) for k,p,t in buildings)[:3]
        h=None
        if len(road):
            rr=xy(road);dh=survey.ground(*rr.T)-road@up*scale
            h=(pts@up*scale+np.median(dh)).tolist()
        splits.append(dict(scale=scale,centroid=q.mean(0).tolist(),nearest_buildings=near,height_m=h,
            sides_m=(np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1)*scale).tolist(),
            median_camera_error_m=np.median(np.linalg.norm(xy(centers)-gps,axis=1))))
    result=dict(frames=keys,measured_px=[p.tolist() for p in pix],corner_errors_px=[a.tolist() for a in errors],
                road_track_count=len(road),gps_splits=splits)
    write_json(root/"window-check.json",result);print(result)

if __name__=="__main__":run(Path(sys.argv[1]))
