"""Register two surveyed crossings to image paint without fitting the facade or GPS."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
import pycolmap as pc
from road_controls import triangulate
from studio_grid import panels

ROOT=Path('build/north-gate-street')
HERE=Path(__file__).resolve().parent

def rectangles():
    raster=cv2.imread(str(ROOT/'pavement-intensity.png'),0)
    _,mask=cv2.threshold(raster,183,255,cv2.THRESH_BINARY)
    rects=[]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        rect=cv2.minAreaRect(contour);(x,z),(w,h),_=rect;area=cv2.contourArea(contour)
        if w*h>0 and 20<area<180 and max(w,h)<20 and area/(w*h)>.58:
            rects.append(rect)
    return rects


def surveyed_marks():
    rects=rectangles()
    # Southern endpoints identified at the curb; the west selection omits its last stripe.
    starts=[(586,345),(562,350),(441,372),(416,376)]
    data=np.load(ROOT/'road-returns.npz')['points'];tree=cKDTree(data[:,:2])
    marks={}
    for group,(x,z) in enumerate(starts):
        for index in range(5):
            ordinal=4-index+int(group>=2)
            approx=np.array([x-1.87*ordinal,z-12.1*ordinal])
            best=min(rects,key=lambda r:np.linalg.norm(r[0]-approx))
            if np.linalg.norm(best[0]-approx)>4:continue
            pos=np.array([553.,5.])+np.array(best[0])*.1
            matched=tree.query_ball_point(pos,.3)
            if len(matched)<4:continue
            marks[index+5*group]=np.array([pos[0],np.median(data[matched,2]),pos[1]])
    return marks


def similarity(x,y):
    xc=x-x.mean(0);yc=y-y.mean(0)
    u,s,vt=np.linalg.svd(xc.T@yc)
    d=np.sign(np.linalg.det(u@vt))
    rot=u@np.diag([1,1,d])@vt
    scale=(s[0]+s[1]+d*s[2])/np.sum(xc**2)
    return lambda points: (points-x.mean(0))@rot*scale+y.mean(0)


def run():
    marks=surveyed_marks()
    raw=json.loads((HERE/'extended-road-controls.json').read_bytes())
    patches=[p for p in raw['patches'] if max(p['errors'])<5 and p['index'] in marks]
    ids=np.array([p['index'] for p in patches]);x=np.array([np.mean(p['xyz'],axis=0) for p in patches]);y=np.array([marks[k] for k in ids])
    model=pc.Reconstruction(ROOT/'long-drive/sparse/0')
    cams={im.name[:-4]:im for im in model.images.values() if im.has_pose}
    pts=[np.array(d['head']+d['transom']+d['lower'])/2+offset for d,offset in zip(panels.values(),[(2400,300),(2750,0)])]
    facade=np.array([p for p,e in triangulate([cams[k] for k in panels],model,pts)])
    wall=json.loads(Path('build/north-gate-wall/profile.json').read_bytes());a,b,n=map(np.array,[wall[k] for k in ('a','b','normal')])
    splits=[('both',np.ones(len(ids),bool)),('west_only',ids>=10),('east_only',ids<10)]
    sols={}
    for label,use in splits:
        if use.sum()<3:continue
        fit=similarity(x[use],y[use]);z=fit(facade);err=np.linalg.norm(fit(x)-y,axis=1)
        sols[label]=dict(fit_errors_m=err[use].tolist(),held_errors_m=err[~use].tolist(),head_alt_m=z[:5,1].tolist(),
            head_stations_m=((z[:5,[0,2]]-a)@((b-a)/np.linalg.norm(b-a))).tolist(),wall_offset_m=float(np.median((z[:,[0,2]]-a)@n)),
            facade_xyz=z.tolist())
    return dict(landmark_ids=ids.tolist(),surveyed_m={str(k):v.tolist() for k,v in marks.items()},fits=sols)
if __name__=='__main__':print(json.dumps(run(),indent=2))
