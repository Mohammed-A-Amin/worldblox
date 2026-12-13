"""Find concentric edge transitions from the fountain-height 2021 returns."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

area=Path(__file__).parent
controls=json.loads((area/'map-controls.json').read_text())
origin=np.array(controls['center'])
a=np.load(area/'CA_AlamedaCo_3_2021.npy')
xy=a[:,:2]-origin
r=np.linalg.norm(xy,axis=1)
finite=(r>2.4)&(r<4.3)&(a[:,2]>82.8)&(a[:,2]<83.9)
xy=xy[finite]; a=a[finite]; cl=(a[:,2]>=83.54)&(a[:,2]<=83.68)
def mismatch(p):
    r=np.linalg.norm(xy-p[:2],axis=1)
    inside=expit((r-p[2])/.042)*expit((p[3]-r)/.042)
    prob=.02+.96*inside
    return float(np.sum(-np.log(np.where(cl,prob,1-prob))))
s=minimize(mismatch,[0,0,2.8,3.75],bounds=[(-.6,.6),(-.6,.6),(2.5,3.15),(3.3,4.05)],method='Nelder-Mead',options={'maxiter':1000})
center=origin+s.x[:2]
inner,outer=s.x[2:]
print('fit',center,inner,outer,s.fun,s.success)
angles=np.arange(0,360,30)
ps=[]
for name in ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
    b=np.load(area/(name+'.npy'))
    r=np.linalg.norm(b[:,:2]-center,axis=1)
    rim=b[(r>inner+.04)&(r<outer-.04)&(b[:,2]>83.43)&(b[:,2]<83.8)]
    ground=b[(r>outer+.38)&(r<5.2)&(b[:,2]<83.5)&(b[:,3]==2)]
    wet=b[(r<inner-.1)&(b[:,2]>82.9)&(b[:,2]<83.5)]
    theta=np.degrees(np.arctan2(rim[:,1]-center[1],rim[:,0]-center[0]))%360
    print(name, 'rim',len(rim),np.quantile(rim[:,2],[.1,.5,.9]),'counts',np.histogram(theta,bins=np.r_[angles,360])[0], 'ground',len(ground),np.quantile(ground[:,2],[.1,.5,.9]),'pool',len(wet),np.quantile(wet[:,2],[.1,.5,.9]))
    ps.append(dict(name=name,cap_count=len(rim),cap_median=float(np.median(rim[:,2])),ground_count=len(ground),ground_median=float(np.median(ground[:,2])),pool_count=len(wet),pool_p10=float(np.quantile(wet[:,2],.1)),pool_median=float(np.median(wet[:,2]))))
( area/'rim-survey.json').write_text(json.dumps(dict(center=center.tolist(),inner_m=inner,outer_m=outer,observations=ps),indent=2))
