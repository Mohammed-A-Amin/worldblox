"""Check a single facade homography against air-survey roof steps excluded from its fit."""
import json
from pathlib import Path
import numpy as np

# Coordinates are on the 760 x 510 crop of the original photo starting at (40,100).
near=np.array([563.,131.])
far=np.array([194.,246.])
base=np.array([566.,438.])
sill=np.array([[223.,327.],[548.,250.]])
rows=[]

def line(a,b):
    return np.cross([*a,1],[*b,1])


def trial(s0,s1,base_h,sill_shift):
    h0=104.42
    left=sill[0]+[0,sill_shift]
    van=np.cross(line(near,far),line(left,sill[1]))
    van=van[:2]/van[2]
    scale=(near[0]-far[0])/(far[0]-van[0])/(s1-s0)
    dz=(base-near)/(base_h-h0)
    def project(s,h):
        return (near+scale*(s-s0)*van+(h-h0)*dz)/(1+scale*(s-s0))
    def inverse(pt):
        mat=np.column_stack((scale*(van-pt),dz))
        ds,dh=np.linalg.solve(mat,pt-near)
        return np.array([ds+s0,dh+h0])
    # Two plausible fascia/roof profile corners on opposite ends of the taller bay;
    # these point associations are hypotheses, independent of the two low-eave anchors.
    checks=[(16.75,108.7,np.array([197.,137.])),(23.75,108.7,np.array([80.,141.]))]
    corners=np.array([[524.,189.],[545.,179.],[546.,247.],[525.,252.]])
    return dict(casement=[inverse(c).tolist() for c in corners],s0=s0,s1=s1,base_height=base_h,sill_shift_px=sill_shift,
                vanishing_point=van.tolist(),checks=[dict(survey=[s,h],photo=p.tolist(),projected=project(s,h).tolist(),
                inverse_error_m=float(np.linalg.norm(inverse(p)-[s,h]))) for s,h,p in checks],
                window_sill_left=inverse(np.array([340.,298.])).tolist(),
                window_sill_right=inverse(np.array([547.,249.])).tolist())


for base_h in [97.65,98.4,99.9]:
    for s0,s1 in [(0.,15.5),(.75,15.9),(1.,16.25)]:
        for shift in [-2,0,2]:
            rows.append(trial(s0,s1,base_h,shift))
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2))
    for key in ['window_sill_left','window_sill_right']:
        print(key,np.min([r[key] for r in rows],axis=0),np.max([r[key] for r in rows],axis=0))
    for i in range(2):
        print('check',i,np.percentile([r['checks'][i]['inverse_error_m'] for r in rows],[0,50,100]))
