"""Tie stereo geometry to physical crosswalk stripes, with alternating stations held out."""
from pathlib import Path
import gzip
import json
import sys
import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree
from shapely.geometry import Point
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def triangulate(model,images,pixels):
    poses=[im.cam_from_world() for im in images]
    uv=[model.camera(im.camera_id).cam_from_img(np.asarray(p,float)) for im,p in zip(images,pixels)]
    pts=cv2.triangulatePoints(poses[0].matrix(),poses[1].matrix(),uv[0].T,uv[1].T).T
    return pts[:,:3]/pts[:,3,None]


def similarity(x,y):
    a=x-x.mean(0);b=y-y.mean(0)
    u,s,v=np.linalg.svd(a.T@b)
    sign=np.sign(np.linalg.det(u@v));R=u@np.diag([1,1,sign])@v
    scale=(s[0]+s[1]+sign*s[2])/np.sum(a*a)
    return lambda p:(p-x.mean(0))@R*scale+y.mean(0)


def run(root):
    m=pc.Reconstruction(root/"sparse/0");by={im.name.split(".")[0]:im for im in m.images.values()}
    ids=["332133629","332133631"]
    pts=[[[164,51],[251,58],[337,62],[428,66],[165,67],[264,73],[363,79],[459,84]],
         [[83,124],[248,129],[414,132],[573,132],[70,176],[281,182],[482,185],[665,184]]]
    pix=[(np.array(p)+[600,720])*3072/1800 for p in pts]
    xyz=triangulate(m,[by[k] for k in ids],pix)
    surveyed=np.array([[318.5,243],[316.5,231],[315,219.5],[312,207],
                       [342.5,239.5],[341,227],[338.5,215],[336.5,203]])*.1+[115,101]
    if not (root/"road-returns.npz").exists():
        sys.path.append(str(Path(__file__).resolve().parents[1]/"north-wall"))
        from road_intensity import run as prepare_road
        prepare_road(root,(115,101,175,151))
    raw=np.load(root/"road-returns.npz")["points"];tree=cKDTree(raw[:,:2])
    z=[np.median(raw[tree.query_ball_point(q,.35),2]) for q in surveyed]
    obs=np.column_stack((surveyed[:,0],z,surveyed[:,1]))
    window=json.loads((root/"window-check.json").read_bytes())
    corners=triangulate(m,[by[k] for k in window["frames"][:2]],window["measured_px"][:2])
    buildings,scenery,_=load_map(Grid(),Path(".cache/osm"))
    out=[]
    for use in [np.ones(8,bool),np.arange(8)%2==0,np.arange(8)%2==1]:
        place=similarity(xyz[use],obs[use]);errors=np.linalg.norm(place(xyz)-obs,axis=1)
        q=place(corners);cen=Point(q[:,[0,2]].mean(0));near=sorted((p.boundary.distance(cen),k,t.get("addr:housenumber")) for k,p,t in buildings)[:3]
        out.append(dict(fit_ids=np.flatnonzero(use).tolist(),control_errors_m=errors.tolist(),corners_m=q.tolist(),nearest=near))
    # The closely spaced paint centers weakly constrain rotation/scale at a
    # distant wall. Use the whole drive for these, and paint for translation.
    cat=json.load(gzip.open("research/berkeley/kartaview-camera-metadata.json.gz"))
    gps={r["id"]:Grid().project(float(r["lng"]),float(r["lat"])) for row in cat["rows"]
         if (r:=dict(zip(cat["columns"],row)))["id"] in by}
    names=sorted(by);centers=np.array([by[k].projection_center() for k in names])
    pos=np.array([gps[k] for k in names]);up=corners[:2].mean(0)-corners[2:].mean(0);up/=np.linalg.norm(up)
    right=corners[1]-corners[0];right-=up*(right@up);right/=np.linalg.norm(right)
    basis=np.column_stack([right,np.cross(right,up)])
    flat=centers@basis;a=flat-flat.mean(0);b=pos-pos.mean(0)
    u,s,v=np.linalg.svd(a.T@b);sign=np.sign(np.linalg.det(u@v))
    rot=u@np.diag([1,sign])@v;scale=(s[0]+sign*s[1])/np.sum(a*a)
    def oriented(p):
        xy=p@basis@rot*scale
        return np.column_stack([xy[:,0],p@up*scale,xy[:,1]])
    for use in [np.ones(8,bool),np.arange(8)%2==0,np.arange(8)%2==1]:
        shift=np.median(obs[use]-oriented(xyz[use]),axis=0)
        errors=np.linalg.norm(oriented(xyz)+shift-obs,axis=1)
        q=oriented(corners)+shift;cen=Point(q[:,[0,2]].mean(0));near=sorted((p.boundary.distance(cen),k,t.get("addr:housenumber")) for k,p,t in buildings)[:3]
        out.append(dict(fit="drive bearings and scale, painted origin",fit_ids=np.flatnonzero(use).tolist(),
                        control_errors_m=errors.tolist(),corners_m=q.tolist(),nearest=near))
    # Independent mapped pillar hydrant visible in the next pair of frames.
    feet=[(np.array(xy)+np.array(uv)/4)*3072/1080 for xy,uv in
          [([670,397],[123,212]),([782,435],[165,217])]]
    hydrant=triangulate(m,[by[k] for k in ["332133631","332133633"]],[[pt] for pt in feet])
    x,z=next(f.geometry.centroid.coords[0] for f in scenery.features if f.id=="n2195109181")
    y=prepare_survey(Grid(),Path(".cache/worldblox")).ground(x,z)
    known=np.array([[x,y,z]])
    for use in [np.ones(8,bool),np.arange(8)%2==0,np.arange(8)%2==1]:
        paint_only=similarity(xyz[use],obs[use])
        fit=similarity(np.vstack((xyz[use],hydrant)),np.vstack((obs[use],known)))
        q=fit(corners);cen=Point(q[:,[0,2]].mean(0));near=sorted((p.boundary.distance(cen),k,t.get("addr:housenumber")) for k,p,t in buildings)[:3]
        out.append(dict(fit="paint and mapped hydrant",world_origin=fit(np.zeros((1,3)))[0].tolist(),
            world_basis=(fit(np.eye(3))-fit(np.zeros((1,3)))).tolist(),fit_ids=np.flatnonzero(use).tolist(),
            paint_only_hydrant_error_m=np.linalg.norm(paint_only(hydrant)-known),
            fitted_hydrant_error_m=np.linalg.norm(fit(hydrant)-known),
            control_errors_m=np.linalg.norm(fit(xyz)-obs,axis=1).tolist(),corners_m=q.tolist(),nearest=near))
    write_json(root/"paint-registration.json",out);print([(o["nearest"][0],np.round(o["control_errors_m"],2)) for o in out])

if __name__=="__main__":run(Path(sys.argv[1]))
