"""Test camera georegistration against a facade not used to fit the horizontal similarity."""
import contextlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from shapely.geometry import LineString
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from doorway_returns import extract

with contextlib.redirect_stdout(io.StringIO()):
    from magnes_window_3d import corners, centers, pos, A, B, cam

def unit(v):return v/np.linalg.norm(v)

up=unit((corners[0]-corners[3])+(corners[1]-corners[2]))
right=unit(corners[1]-corners[0]-up*((corners[1]-corners[0])@up))
# east/south map axes increase clockwise when seen from above.
basis=np.column_stack([right,np.cross(right,up)])
flat=centers@basis
def horizontal(indices):
    x,y=flat[indices],pos[indices]
    u,sv,v=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
    sign=np.sign(np.linalg.det(u@v))
    rot=u@np.diag([1,sign])@v
    scale=(sv[0]+sign*sv[1])/np.sum((x-x.mean(0))**2)
    return lambda p:((p@basis)-x.mean(0))@rot*scale+y.mean(0),scale

grid=Grid()
b,_,_=load_map(grid,Path('.cache/osm'))
poly=next(p for k,p,t in b if k=='w37060579')
edge=np.array(poly.exterior.coords)[[6,9]];axis=unit(edge[1]-edge[0])
normal=np.array([axis[1],-axis[0]])
survey=prepare_survey(grid,Path('.cache/worldblox'))
root=Path('build/magnes-drive')
# Only central roadway image patches in both photographs, excluding parked vehicles and sidewalks.
masks=[[(.40,.98),(.70,.98),(.63,.75),(.55,.67),(.52,.66),(.47,.78)],
       [(.39,.98),(.70,.98),(.63,.77),(.56,.69),(.51,.68),(.46,.78)]]
kp=[];desc=[]
for name,r in zip(('513464705','513464625'),masks):
    im=cv2.imread(str(root/'images'/(name+'.jpg')),0); mask=np.zeros_like(im)
    cv2.fillPoly(mask,[np.int32(np.array(r)*[im.shape[1],im.shape[0]])],255)
    k,d=cv2.SIFT_create().detectAndCompute(im,mask);kp.append(np.array([v.pt for v in k]));desc.append(d)
matches=[a for a,b in cv2.BFMatcher().knnMatch(*desc,k=2) if a.distance<.75*b.distance]
src=np.array([kp[0][a.queryIdx] for a in matches]);dst=np.array([kp[1][a.trainIdx] for a in matches])
_,idx=np.unique(src.round(),axis=0,return_index=True);src,dst=src[idx],dst[idx]
H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
src,dst=src[inliers.ravel()>0],dst[inliers.ravel()>0]
h=cv2.triangulatePoints(A.matrix(),B.matrix(),cam.cam_from_img(src).T,cam.cam_from_img(dst).T).T
pts=h[:,:3]/h[:,3,None]
good=np.array([np.linalg.norm(cam.img_from_cam(A*p)-s)<3 and np.linalg.norm(cam.img_from_cam(B*p)-d)<3 and (A*p)[2]>0 and (B*p)[2]>0 for p,s,d in zip(pts,src,dst)])
pts=pts[good]
records=[]
for exclude in (None,0,1,2,3):
    keep=np.array([i for i in range(4) if i!=exclude]);mapxy,scale=horizontal(keep)
    xy=mapxy(corners)
    road=mapxy(pts); dz=survey.ground(*road.T)-(pts@up)*scale
    heights=(corners@up)*scale+np.median(dz)
    records.append(dict(excluded=exclude,scale=scale,wall_dist_m=((xy-edge[0])@normal).tolist(),
        station_m=((xy-edge[0])@axis).tolist(),height_m=heights.tolist(),
        gps_errors_m=np.linalg.norm(mapxy(centers)-pos,axis=1).tolist(),
        road_vertical_origin_p10_p90=np.quantile(dz,[.1,.9]).tolist()))
res=records[0]
station=np.mean(res['station_m']);hlo,hhi=min(res['height_m']),max(res['height_m'])
flight={}
for name in ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
    cloud=extract(grid,LineString(edge).buffer(3),name,classes=(0,1,2,3,4,5,6))
    st=(cloud[:,:2]-edge[0])@axis; depth=(cloud[:,:2]-edge[0])@normal
    near=(abs(st-station)<3)&(abs(depth)<1.5)&(cloud[:,2]>=hlo-.5)&(cloud[:,2]<=hhi+.5)
    flight[name]=dict(points_in_predicted_window_zone=int(near.sum()),median_depth_m=float(np.median(depth[near])) if near.any() else None)
print(json.dumps(dict(road_matches=len(src),road_points=len(pts),east_south_ends=edge.tolist(),camera_splits=records,flights=flight),indent=2))
