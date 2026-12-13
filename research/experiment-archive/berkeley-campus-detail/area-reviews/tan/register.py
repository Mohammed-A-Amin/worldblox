"""Estimate portico dimensions from two views and surveyed piers."""
import json
from pathlib import Path
import numpy as np

D=Path(__file__).parent
FRONT=-2.475
Y=106.58
# Center of the east and west piers bounding the signed middle opening.
LOC=[(15.99,0),(10.05,0),(10.05,1),(15.99,1)]
FULL=[[196,469],[594,489],[582,163],[197,199]]
WIDE=[[438,660],[574,693],[575,583],[438,599]]

def estimate(src, size, focal, source):
    K=np.array([[focal,0,size[0]*.5],[0,focal,size[1]*.5],[0,0,1]])
    a=[]; b=[]
    for (s,y),(x,v) in zip(LOC,src):
        a.extend([[s,y,1,0,0,0,-x*s,-x*y],[0,0,0,s,y,1,-v*s,-v*y]])
        b.extend([x,v])
    h=np.r_[np.linalg.solve(a,b),1].reshape(3,3)
    cam=np.linalg.solve(K,h)
    axis,y_axis,t=cam.T
    scale=np.linalg.norm(axis)
    top=np.linalg.norm(y_axis)/scale
    axis,y_axis,t=axis/scale,y_axis/np.linalg.norm(y_axis),t/scale
    if t[2]<0: axis,y_axis,t=-axis,-y_axis,-t
    a,_,b=np.linalg.svd(np.c_[axis,y_axis,np.cross(axis,y_axis)])
    r=a@b
    eye=-r.T@t
    if eye[2]<0:
        r[:,2]*=-1
        eye=-r.T@t
    if eye[2]<0:
        raise ValueError('camera expected outside north portico')
    def plane(px,*, y=None,d=None):
        direct=r.T@np.linalg.solve(K,np.r_[px,1.])
        k=(y-Y-eye[1])/direct[1] if y is not None else (d-FRONT-eye[2])/direct[2]
        return eye+direct*k+[0,Y,FRONT]
    print(source,'top',top+Y,'camera',eye+[0,Y,FRONT], 'ortho err',axis@y_axis)
    if source=='north':
        for px in [(397,436),(271,441),(432,431),(506,433),(659,438),(754,441)]:
            print(px,plane(px,y=Y))
        for x in [-4.55,-4.75,-5.0,-5.35,-5.65,-6]:
            print('depth',x, 'door',plane([467,431],d=x),plane([467,304],d=x))
    return top+Y

r=[estimate(FULL,(800,600),fx,'north') for fx in [525,575,625,675]]
o=[estimate(WIDE,(1200,800),fx,'wide') for fx in [750,900,1050,1200]]
