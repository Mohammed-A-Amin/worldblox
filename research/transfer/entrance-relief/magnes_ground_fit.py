"""Compare gravity inferred from window jambs with a fit to directly observed roadway elevations."""
from contextlib import redirect_stdout
from io import StringIO
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
with redirect_stdout(StringIO()):
    from magnes_registration import up,basis,flat,centers,pos,pts,corners,edge,axis,normal,survey,src,good,horizontal

mapxy,scale=horizontal(np.arange(len(centers)))
eye=np.eye(3)
xz=(mapxy(eye)-mapxy(np.zeros((1,3))))/scale
R=np.stack([xz[:,0],up,xz[:,1]])
start_xyz=np.array([*mapxy(np.zeros((1,3)))[0],0.])
start_xyz[[1,2]]=start_xyz[[2,1]]
start_xyz[1]=np.median(survey.ground(*mapxy(pts).T)-scale*(pts@up))
initial=np.r_[Rotation.from_matrix(R).as_rotvec(),np.log(scale),start_xyz]
def transform(p,parameters):
    return Rotation.from_rotvec(parameters[:3]).apply(p)*np.exp(parameters[3])+parameters[4:]
def fit(use,wall):
    def residuals(params):
        c=transform(centers,params)
        g=transform(pts[use],params)
        gps=(c[:,[0,2]]-pos).ravel()
        road=g[:,1]-survey.ground(g[:,0],g[:,2])
        residual=[gps/.9,road/.12]
        if wall:
            w=transform(corners,params)
            residual.append(((w[:,[0,2]]-edge[0])@normal-.50)/.25)
        return np.concatenate(residual)
    return least_squares(residuals,initial,loss='soft_l1',max_nfev=120).x
records=[]
# Checkerboard and near/far fits test sensitivity to support distribution.
uv=src[good]; masks=[np.ones(len(pts),bool),(np.floor(uv[:,0]/100)+np.floor(uv[:,1]/100))%2==0,uv[:,1]<np.median(uv[:,1])]
for name,mask in zip(('all','checkerboard','far_half'),masks):
    for wall in [False,True]:
        params=fit(mask,wall);road=transform(pts,params)
        err=road[:,1]-survey.ground(road[:,0],road[:,2])
        c=transform(corners,params);cam=transform(centers,params)
        records.append(dict(split=name,wall_constraint=wall,scale=float(np.exp(params[3])),
          train_median_road_abs_m=float(np.median(abs(err[mask]))),
          held_median_road_abs_m=float(np.median(abs(err[~mask]))) if (~mask).any() else None,
          camera_rms_xy_m=float(np.sqrt(np.mean(np.sum((cam[:,[0,2]]-pos)**2,axis=1)))),
          station_m=((c[:,[0,2]]-edge[0])@axis).tolist(),heights_m=c[:,1].tolist(),
          facade_offsets_m=((c[:,[0,2]]-edge[0])@normal).tolist()))
print(json.dumps(records,indent=2))
