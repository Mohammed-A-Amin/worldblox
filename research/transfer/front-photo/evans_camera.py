"""Register a geolocated tower photograph to survey-measured roof projections."""
from hashlib import sha1
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares


def camera(photo,scans,prefix):
    image=Image.open(photo)
    ratio=image.width/820
    focal=image.getexif().get_ifd(34665)[41989]*820/36
    center=np.array([410.,image.height/(2*ratio)])
    rows=json.loads(scans.read_bytes())["candidates"]
    # Image measurements on a 1038 px crop with top-left (185,76) in the 820 px preview.
    labels={2:[(45,24),(64,32),(83,41),(104,51),(125,62),(147,74),(171,87),(197,100)],
            3:[(320,107),(451,105),(586,104),(714,102),(843,100),(964,99)]}
    xyz=[]
    uv=[]
    for wall,marks in labels.items():
        d=np.load(f"{prefix}-0-{wall}.npz")
        seq=next(r["points"] for r in rows if r["name"]==prefix.name and r["wall"]==wall)
        for (s,n,z),px in zip(seq,marks,strict=True):
            hit=(abs(d["st"]-s)<.6)&(abs(d["side"]-n)<1.1)&(abs(d["z"]-145.98)<.1)
            st=np.median(d["st"][hit]); dep=np.quantile(d["side"][hit],.96)
            x,y=d["a"]+st*d["d"]+dep*d["v"]
            xyz.append([x,np.median(d["z"][hit]),y])
            uv.append(np.array([185,76])+np.array(px)/2.5)
    xyz,uv=np.array(xyz),np.array(uv)
    origin=xyz.mean(axis=0)
    xyz-=origin
    hold=np.array([2,6,10,12]); train=np.delete(np.arange(len(xyz)),hold)
    def matrix(f):
        return np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1.]])
    ok,r,t=cv2.solvePnP(xyz[train],uv[train],matrix(focal),None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("Could not solve roof camera")
    def pix(world,v):
        return cv2.projectPoints(np.asarray(world,float),v[:3],v[3:6],matrix(v[6]),None)[0][:,0]
    # Two visible vertical pier edges constrain perspective below the roof plane.
    lines=[((312,123),(312,388)),((570,122),(562,385))]
    def residual(v):
        rev=cv2.Rodrigues(v[:3])[0]@np.array([0.,1.,0.])
        infinity=matrix(v[6])@rev
        errors=[]
        for a,b in lines:
            line=np.cross([*a,1.],infinity)
            errors.append(np.dot(line,[*b,1.])/np.linalg.norm(line[:2]))
        return np.r_[(pix(xyz[train],v)-uv[train]).ravel(),errors,(v[6]-focal)/150]
    fit=least_squares(residual,np.r_[r.ravel(),t.ravel(),focal],bounds=([-np.inf]*6+[500],[np.inf]*6+[4000]))
    v=fit.x
    report=dict(focal_prior_px=focal,focal_px=v[6],held_roof_errors_px=np.linalg.norm(pix(xyz[hold],v)-uv[hold],axis=1).tolist(),
                train_rms_px=float(np.sqrt(np.mean((pix(xyz[train],v)-uv[train])**2))),
                vertical_errors_px=residual(v)[-3:-1].tolist(),source_sha1=sha1(photo.read_bytes()).hexdigest())
    def project(world):
        return pix(np.asarray(world)-origin,v)*ratio
    return project,report


if __name__=="__main__":
    import sys
    print(camera(*map(Path,sys.argv[1:]))[1])


def west_camera(photo,scans,prefix):
    """Calibrate the lawn exposure with eight surveyed tips, two plumb lines and EXIF."""
    image=Image.open(photo)
    ratio=image.width/820
    if sha1(photo.read_bytes()).hexdigest()!="e0c42c9a7d534d73f91a313423a98f3a5e9d6221":
        raise ValueError("Unknown lawn exposure")
    points=next(r["points"] for r in json.loads(scans.read_bytes())["candidates"]
                if r["name"]==prefix.name and r["wall"]==2)
    d=np.load(f"{prefix}-0-2.npz")
    world=[]
    for s,n,_ in points:
        mask=(abs(d["st"]-s)<.6)&(abs(d["side"]-n)<1.1)&(abs(d["z"]-145.98)<.1)
        xy=d["a"]+np.median(d["st"][mask])*d["d"]+np.quantile(d["side"][mask],.96)*d["v"]
        world.append([xy[0],np.median(d["z"][mask]),xy[1]])
    world=np.array(world)
    measured=(np.array([[52,87],[116,79],[184,70],[249,61],[322,51],[395,42],[471,32],[547,22]])+[670,380])/2
    origin=world.mean(axis=0)
    # Camera GPS mapped into the same local metre frame as the survey.
    gps=np.array([(-122.25952778+122.267)/.0178*1566.1366,(37.8754-37.87299444)/.0073*810.2566])
    center=np.array([gps[0],100.,gps[1]])-origin
    forward=-center/np.linalg.norm(center)
    right=np.cross(forward,[0.,1,0]);right/=np.linalg.norm(right)
    rotation=np.stack([right,np.cross(forward,right),forward])
    # The 35 mm equivalent refers to the diagonal across sensor aspect ratios.
    focal=image.getexif().get_ifd(34665)[41989]*np.hypot(820,615)/np.hypot(36,24)
    def pix(x,v):
        k=np.array([[v[6],0,410.],[0,v[6],307.5],[0,0,1.]])
        return cv2.projectPoints(np.asarray(x,float)-v[3:6],v[:3],np.zeros(3),k,None)[0][:,0]
    train=[0,1,3,4,6,7]; hold=[2,5]
    def residual(v):
        pred=pix(world-origin,v)
        low=pix(world-origin-[0,30,0],v)
        # At y=420 px the first and last projecting piers are visible above foliage.
        along=(420-pred[[0,7],1])/(low[[0,7],1]-pred[[0,7],1])
        line_x=pred[[0,7],0]+along*(low[[0,7],0]-pred[[0,7],0])
        return np.r_[(pred[train]-measured[train]).ravel(),line_x-[355,619],
                     (v[[3,5]]+origin[[0,2]]-gps)/3,(v[6]-focal)/20]
    v=least_squares(residual,np.r_[cv2.Rodrigues(rotation)[0].ravel(),center,focal]).x
    delta=pix(world-origin,v)-measured
    report=dict(source_sha1=sha1(photo.read_bytes()).hexdigest(),focal_px=v[6],focal_prior_px=focal,
                held_roof_errors_px=np.linalg.norm(delta[hold],axis=1).tolist(),
                train_rms_px=float(np.sqrt(np.mean(delta[train]**2))))
    return lambda xyz:pix(np.asarray(xyz)-origin,v)*ratio,report
