"""Fit a metric street-camera transform using corresponding crosswalk paint and surveyed ground."""
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from worldblox.grid import Grid
from worldblox.survey import prepare_survey

ROOT=Path('build/north-gate-street/stereo')
# Approximate search centers in two cropped display previews, measured before fitting.
SPECS=[
 ('332129039',(1000,1260),990/1070,[(400,37),(518,37),(635,37),(749,36),(862,38),
                                       (382,52),(510,52),(636,51),(767,50),(900,49)],(55,10)),
 ('332129041',(1170,1410),990/1540,[(136,19),(310,22),(480,21),(649,18),(802,15),
                                       (80,66),(293,65),(515,61),(722,55),(923,46)],(120,31))]


WEST=[
 ('332129037',(900,1230),1020/1120,[(261,32),(376,33),(494,35),(616,35),(733,35),
                                       (230,46),(359,47),(485,48),(615,49),(747,49)],(49,9)),
 ('332129039',(600,1410),.5,[(142,22),(271,27),(416,33),(568,35),(713,36),
                               (42,55),(213,63),(389,72),(578,73),(761,71)],(138,36))]


def get_marks(spec,root=ROOT):
    key,offset,ratio,seeds,half=spec
    im=cv2.imread(str(root/'images'/(key+'.jpg')),cv2.IMREAD_GRAYSCALE)
    marks={}
    for i,seed in enumerate(seeds):
        center=np.rint(np.array(seed)/ratio+offset).astype(int)
        rx,ry=half
        x,y=center-[rx,ry]
        crop=im[y:y+2*ry+1,x:x+2*rx+1]
        _,mask=cv2.threshold(cv2.GaussianBlur(crop,(3,3),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea)
        chosen=None
        for eps in np.linspace(.009,.055,20):
            pts=cv2.approxPolyDP(contour,eps*cv2.arcLength(contour,True),True)[:,0]
            if len(pts)==4:
                chosen=pts;break
        if chosen is None or cv2.contourArea(contour)<.1*crop.size:continue
        if np.any((chosen==[0,0])|(chosen==[crop.shape[1]-1,crop.shape[0]-1])):continue
        top,bot=np.split(chosen[np.argsort(chosen[:,1])],2)
        marks[i]=np.vstack([top[np.argsort(top[:,0])],bot[np.argsort(bot[:,0])]])+[x,y]
    return marks


def triangulate(cams,model,marks):
    result=[]
    for pts in zip(*marks):
        design=[]
        for im,p in zip(cams,pts):
            cam=model.camera(im.camera_id);uv=cam.cam_from_img(p);P=im.cam_from_world().matrix()
            design.extend([uv[0]*P[2]-P[0],uv[1]*P[2]-P[1]])
        h=np.linalg.svd(design)[2][-1];xyz=h[:3]/h[3]
        error=[np.linalg.norm(model.camera(im.camera_id).img_from_cam(im.cam_from_world()*xyz)-p) for im,p in zip(cams,pts)]
        result.append((xyz,max(error)))
    return result


def run(extended=False):
    root=ROOT.parent/'long-drive' if extended else ROOT
    model=pc.Reconstruction(root/'sparse/0')
    cams=sorted(model.images.values(),key=lambda im:im.name)
    by_id={im.name[:-4]:im for im in cams}
    patches=[]
    for crossing,specs in enumerate([SPECS,WEST] if extended else [SPECS]):
        marks=[get_marks(s,root) for s in specs]
        pairs=[by_id[s[0]] for s in specs]
        for i in sorted(marks[0].keys()&marks[1].keys()):
            tri=triangulate(pairs,model,[m[i] for m in marks])
            patches.append(dict(index=i+crossing*10,xyz=[p.tolist() for p,e in tri],errors=[float(e) for p,e in tri]))
    grid=Grid();survey=prepare_survey(grid,Path('.cache/worldblox'))
    meta=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
    rows={v[0]:v for v in meta['rows']}
    gps=np.array([grid.project(float(rows[im.name[:-4]][5]),float(rows[im.name[:-4]][4])) for im in cams])
    centers=np.array([im.projection_center() for im in cams])
    data=json.loads(Path(__file__).with_name('triangulated.json').read_bytes())
    lattice=np.array(data['points_in_sfm'])
    if extended:
        from studio_grid import panels
        points=[np.array(d['head']+d['transom']+d['lower'])/2+offset for d,offset in zip(panels.values(),[(2400,300),(2750,0)])]
        lattice=np.array([p for p,e in triangulate([by_id[k] for k in panels],model,points)])
    accepted=[p for p in patches if max(p['errors'])<5]
    if len(accepted)<3:return dict(patches=patches,accepted=len(accepted))
    xyz=np.array([c for p in accepted for c in p['xyz']])
    labels=np.repeat([p['index'] for p in accepted],4)
    # Anchor yaw with GPS travel and the positive up direction with the camera body.
    up=np.mean([-im.cam_from_world().rotation.matrix()[1] for im in cams],axis=0)
    up/=np.linalg.norm(up)
    forward=centers[-1]-centers[0];forward-=up*(forward@up);forward/=np.linalg.norm(forward)
    delta=gps[-1]-gps[0];delta/=np.linalg.norm(delta)
    target=np.array([delta[0],0,delta[1]])
    src=np.stack([forward,up,np.cross(forward,up)],axis=1)
    dst=np.stack([target,[0,1,0],np.cross(target,[0,1,0])],axis=1)
    rot=Rotation.from_matrix(dst@src.T)
    ref=centers.mean(axis=0)
    scale=np.linalg.norm(gps[-1]-gps[0])/np.linalg.norm(centers[-1]-centers[0])
    t=np.r_[gps[:,0].mean(),survey.ground(*gps.mean(axis=0))+1.65,gps[:,1].mean()]
    initial=np.r_[rot.as_rotvec(),np.log(scale),t]
    def transform(p,par):
        return Rotation.from_rotvec(par[:3]).apply(p-ref)*np.exp(par[3])+par[4:]
    def residual(par,use):
        c=transform(centers,par)
        q=transform(xyz[use],par)
        return np.r_[((c[:,[0,2]]-gps)/1.).ravel(),(q[:,1]-survey.ground(q[:,0],q[:,2]))/.18]
    wall=json.loads(Path('build/north-gate-wall/profile.json').read_bytes())
    a,b,n=map(np.array,[wall[k] for k in ('a','b','normal')])
    trials=[]
    splits=[('column_'+str(c),labels%5!=c) for c in sorted(set(labels%5))]
    if extended:
        splits.extend([('crossing_'+str(c),labels//10!=c) for c in sorted(set(labels//10))])
    for split,use in splits:
        # Hold out both rows in the same lateral column to avoid adjacent-mark leakage.
        if use.sum()<4:continue
        fit=least_squares(residual,initial,args=(use,),loss='soft_l1',max_nfev=400)
        q=transform(xyz[~use],fit.x)
        points=transform(lattice,fit.x);c=transform(centers,fit.x)
        trials.append(dict(split=split,held_mae_m=float(np.abs(q[:,1]-survey.ground(q[:,0],q[:,2])).mean()),
            gps_rms_m=float(np.sqrt(np.mean(np.sum((c[:,[0,2]]-gps)**2,axis=1)))),
            head_elevations_m=points[:5,1].tolist(),offset_m=float(np.median((points[:,[0,2]]-a)@n)),
            stations_m=((points[:5,[0,2]]-a)@((b-a)/np.linalg.norm(b-a))).tolist()))
    return dict(patches=patches,accepted=len(accepted),held=trials)


if __name__=='__main__':
    import sys
    print(json.dumps(run('--extended' in sys.argv),indent=2))
