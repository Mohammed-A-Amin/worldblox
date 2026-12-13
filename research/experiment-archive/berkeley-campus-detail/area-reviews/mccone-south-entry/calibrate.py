"""Project the McCone Hall south entry using survey-anchored balcony corners."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

D=Path(__file__).parent
A,B=8.904255173516761,21.8031207702313
TOP,RAIL,FRONT=97.67,98.71,.8662984885926898
REFERENCE_D=.6098057931615575
OBS=np.array([[206,328],[589,330],[213,286],[586,306]],float)
WORLD=np.array([[A,TOP,FRONT],[B,TOP,FRONT],[A+.055,RAIL,REFERENCE_D],[B-.055,RAIL,REFERENCE_D]])
DETAIL={
    'west_door_head':[[245,374],[363,373]],
    'west_door_floor':[[245,469],[363,466]],
    'east_picture_top':[[436,373],[531,372]],
    'east_picture_sill_visible':[[436,445],[532,440]],
    'west_narrow_outer_frame':[[108,375],[160,375],[161,469],[107,469]],
    'east_next_narrow_frame':[[584,372],[614,372],[617,426],[586,426]],
    'entry_step_bottom':[[270,496],[404,488]],
}

def calibrate(focal):
    k=np.array([[focal,0,400],[0,focal,300],[0,0,1]])
    def forward(p,xyz):
        r=Rotation.from_rotvec(p[:3]).as_matrix()
        q=(xyz-p[3:])@r.T
        u=q@k.T
        return u[:,:2]/u[:,2,None]
    params=least_squares(lambda p:(forward(p,WORLD)-OBS).ravel(), [np.pi,0,0,13,95,20],
                         bounds=([-10,-10,-10,-10,94.65,6],[10,10,10,40,95.45,60]),max_nfev=400).x
    r=Rotation.from_rotvec(params[:3]).as_matrix()
    eye=params[3:]
    def project(points,*,depth=None,elevation=None):
        ray=np.linalg.solve(k,np.c_[points,np.ones(len(points))].T).T@r
        dim,pos=(2,depth) if depth is not None else (1,elevation)
        t=(pos-eye[dim])/ray[:,dim]
        return eye+ray*t[:,None]
    p={k:project(v,depth=-1.275).tolist() for k,v in DETAIL.items()}
    p['grade_at_bottom_step']=project(DETAIL['entry_step_bottom'],elevation=93.24).tolist()
    return {'focal_px':focal,'eyes':eye.tolist(),'calibration_residual_px':np.linalg.norm(forward(params,WORLD)-OBS,axis=1).tolist(),
            'world_apertures_s_y_d':p}

fits=[calibrate(f) for f in (590,620,647,675)]
(D/'camera-fit.json').write_text(json.dumps(fits,indent=2)+'\n')
for f in fits:
 print('f',f['focal_px'],np.round(f['eyes'],2),np.round(f['calibration_residual_px'],2))
 for key,pts in f['world_apertures_s_y_d'].items():
  print(key,np.round(pts,2))
