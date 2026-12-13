import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

D=Path(__file__).parent

def prediction(model, s, x):
    ridge,east_pitch,north_pitch,ridge_y,axis_pitch=model
    return ridge_y + (s-13)*axis_pitch-np.maximum((x-ridge)*east_pitch, (ridge-x)*north_pitch)

raw=[np.load(D/'survey'/f'{a}.npy') for a in ['primary_lidar','evaluation_only_lidar']]
for source,a in zip(['2021','2018'],raw):
    coeff=[7.1,.61,.64,106.3,0]
    for pct,p in enumerate([.50,.23,.16]):
        s,x,y,c,f,n=a.T
        roof=(c==6)|((c==1)&(f==1)&(n==1))
        keep=roof & (s>2) & (s<24) & (x>2.35) & (x<11.4) & (abs(y-prediction(coeff,s,x))<p)
        coeff=least_squares(lambda coef: (y[keep]-prediction(coef,s[keep],x[keep])),coeff,loss='huber',f_scale=.07).x
    print(source,coeff, 'n',np.count_nonzero(keep), 'mae',float(np.mean(np.abs(y[keep]-prediction(coeff,s[keep],x[keep])))),flush=True)
    for start in np.arange(-4,32,1):
        near=(s>=start)&(s<start+1)&roof&(x>1.5)&(x<13)&(abs(y-prediction(coeff,s,x))<.18)
        k=len(y[near])
        if k: print(start,k,np.round(np.quantile(x[near],[0,.5,1]),2),np.round(np.quantile(y[near],[0,.5,1]),2),flush=True)
    print('transverse bands',flush=True)
    ii=(s>=2)&(s<24)&roof&(abs(y-prediction(coeff,s,x))<.18)
    for z in np.arange(0,14,.25):
        selected=ii&(x>=z)&(x<z+.25)
        print(z,np.count_nonzero(selected),np.unique(np.floor(s[selected])).size,flush=True)
