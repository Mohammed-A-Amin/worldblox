"""Fit metric wall rectangles to two sets of independent window-detector boxes."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import pycolmap as pc
from scipy.optimize import least_squares
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json


def bounds(q):
    return np.r_[q.min(0),q.max(0)]


def iou(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)


def run(root,feature="w826209260",edge_index=7):
    controls=next(r for r in json.loads((root/"paint-registration.json").read_bytes()) if r.get("fit")=="paint and mapped hydrant")
    offset=np.array(controls["world_origin"]);basis=np.array(controls["world_basis"]);inverse=np.linalg.inv(basis)
    frames=["332133633","332133635","332133637"]
    model=pc.Reconstruction(root/"sparse/0");images={i.name[:-4]:i for i in model.images.values()}
    poses=[images[k].cam_from_world() for k in frames];cams=[model.camera(images[k].camera_id) for k in frames]
    def project(v,i):
        return cams[i].img_from_cam(poses[i]*((v-offset)@inverse))
    predictions=json.loads((root/"window-detections.json").read_bytes())["images"]
    proposals=[[np.array(p["box"]) for p in predictions[k]["sliced"]] for k in frames]
    poly=next(p for k,p,_ in load_map(Grid(),Path(".cache/osm"))[0] if k==feature)
    o,w=np.array(poly.exterior.coords)[edge_index:edge_index+2];axis=w-o;length=np.linalg.norm(axis);axis/=length
    n=np.array([axis[1],-axis[0]])
    def corners(params):
        x,y,d,width,height=params
        # image-left corresponds to increasing footprint station
        xy=o+(x+width*np.array([.5,-.5,-.5,.5]))[:,None]*axis+d*n
        return np.column_stack([xy[:,0],y+height*np.array([.5,.5,-.5,-.5]),xy[:,1]])
    gradients=[]
    for key in frames[:2]:
        im=cv2.imread(str(root/"images"/(key+".jpg")),0)
        img=cv2.GaussianBlur(im,(3,3),.7)
        gradients.append([cv2.Sobel(img,cv2.CV_32F,*axis,ksize=3) for axis in [(1,0),(0,1)]])
    def refine(v):
        x,y,d,width,height=v
        initial=np.array([x-width/2,x+width/2,y-height/2,y+height/2])
        limits=initial.copy()
        def params(l):
            return [(l[0]+l[1])/2,(l[2]+l[3])/2,d,l[1]-l[0],l[3]-l[2]]
        for iteration in range(2):
            for idx,(a,b) in enumerate([(1,2),(0,3),(3,2),(0,1)]):
                scores=[];offsets=np.arange(-.3,.301,.015)
                for step in offsets:
                    l=limits.copy();l[idx]=initial[idx]+step;v3=corners(params(l));score=0.
                    for i,(gx,gy) in enumerate(gradients):
                        uv=project(v3,i)[[a,b]]
                        dx,dy=uv[1]-uv[0];norm=np.hypot(dx,dy)
                        coords=uv[0]+np.linspace(.1,.9,25)[:,None]*(uv[1]-uv[0])
                        xs,ys=coords.round().astype(int).T
                        edge=(gx[ys,xs]*dy-gy[ys,xs]*dx)/norm
                        score+=abs(np.median(edge))
                    scores.append(score-20*abs(step))
                limits[idx]=initial[idx]+offsets[np.argmax(scores)]
        return np.asarray(params(limits))
    result=[]
    for j,a in enumerate(proposals[0]):
        for k,b in enumerate(proposals[1]):
            centers=[(q[2:]+q[:2])/2 for q in (a,b)]
            h=cv2.triangulatePoints(poses[0].matrix(),poses[1].matrix(),cams[0].cam_from_img(centers[0])[:,None],cams[1].cam_from_img(centers[1])[:,None])[:,0]
            if abs(h[3])<1e-8:continue
            xyz=(h[:3]/h[3])@basis+offset;delta=xyz[[0,2]]-o
            x,d=delta@axis,delta@n
            if not (-.5<x<length+.5 and abs(d)<1.4 and 70<xyz[1]<87):continue
            def err(v):
                return np.concatenate([(bounds(project(corners(v),i))-q)/np.tile(np.maximum(5,q[2:]-q[:2]),2) for i,q in enumerate((a,b))])
            lower=[0,70,-1,.3,.3];upper=[length,87,1,4,4]
            init=np.clip([x,xyz[1],d,1.2,1.3],lower,upper)
            fit=least_squares(err,init,bounds=(lower,upper))
            x,y,d,width,height=fit.x
            if x-width/2<-.05 or x+width/2>length+.05 or abs(d)>.98:continue
            q3=corners(fit.x);pix=[project(q3,i) for i in range(3)]
            overlaps=[iou(bounds(uv),ref) for uv,ref in zip(pix[:2],(a,b))]
            if min(overlaps)<.65:continue
            other=max(iou(bounds(pix[2]),v) for v in proposals[2])
            fine=refine(fit.x);refined_q=corners(fine)
            result.append(dict(refined_params=fine.tolist(),refined_corners=refined_q.tolist(),
                               refined_uv=[project(refined_q,i).tolist() for i in range(3)],box_indices=[j,k],fit_iou=overlaps,third_max_iou=other,params=fit.x.tolist(),corners=q3.tolist(),projected=[q.tolist() for q in pix]))
    filename="automatic-opening-fits.json" if (feature,edge_index)==("w826209260",7) else f"opening-fits-{feature}-{edge_index}.json"
    write_json(root/filename,result)
    print([(r["box_indices"],r["fit_iou"],r["third_max_iou"],r["params"]) for r in result])

if __name__=="__main__":run(Path(sys.argv[1]),*([sys.argv[2],int(sys.argv[3])] if len(sys.argv)>2 else []))
