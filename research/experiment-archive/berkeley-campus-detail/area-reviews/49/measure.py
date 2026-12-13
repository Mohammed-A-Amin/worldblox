"""Inspect plan/photo registration and the two airborne surveys in a common frame."""
import numpy as np
from PIL import Image
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
START=np.array([68.4789,-262.5453])
MID=np.array([82.3366,-266.7076])
END=np.array([95.2088,-270.2483])
AXIS=(END-START)/np.linalg.norm(END-START)
OUT=np.array([-AXIS[1],AXIS[0]])
WIDTH=float((END-START)@AXIS)

def homography(source,target):
    rows=[]
    rhs=[]
    for (x,y),(s,t) in zip(source,target,strict=True):
        rows.extend([[x,y,1,0,0,0,-s*x,-s*y],[0,0,0,x,y,1,-t*x,-t*y]])
        rhs.extend([s,t])
    return np.r_[np.linalg.solve(rows,rhs),1].reshape(3,3)

def project(matrix,points):
    points=np.asarray(points)
    p=np.c_[points,np.ones(len(points))]@matrix.T
    return p[:,:2]/p[:,2,None]

MAIN_CORNERS=[[239,181],[1062,52],[1121,426],[227,457]]
H=homography(MAIN_CORNERS,[[0,1],[WIDTH,1],[WIDTH,0],[0,0]])
# Trace the actual aperture where the dark reveal meets the granite face.
TRACES=[
 [[316,454],[317,285],[320,264],[328,243],[340,225],[353,210],[370,199],[386,193],[403,191],[419,197],[433,206],[443,221],[451,242],[455,267],[456,445]],
 [[516,447],[517,251],[520,231],[530,207],[542,189],[557,174],[575,164],[597,159],[620,160],[641,168],[657,182],[669,201],[676,225],[680,241],[686,441]],
 [[754,437],[745,220],[748,195],[759,171],[775,152],[795,138],[817,128],[842,125],[867,128],[891,139],[909,155],[923,177],[931,202],[947,431]],
]
if __name__=="__main__":
    for trace in TRACES:
        print("photo",project(H,trace).round(2).tolist())
    for name in ("primary","heldout"):
        p=np.load(HERE/(name+".npz"))["points"]
        ds=p[:,:2]-ORIGIN[[0,2]]-START
        s=ds@AXIS
        d=ds@OUT
        z=p[:,2]
        keep=(s>0)&(s<WIDTH)&(d>-1)&(d<9)
        hist,_,_=np.histogram2d(d[keep],z[keep],bins=[np.arange(-1,9,.15),np.arange(102,124,.1)])
        if hist.max():
            Image.fromarray((np.log1p(hist.T[::-1])/np.log1p(hist.max())*255).astype("uint8")).resize((660,660)).save(HERE/(name+"-profile.png"))
        for span in [(10,18),(2,8),(19,25)]:
            print(name,span)
            for lower in np.arange(-.6,6,.3):
                vals=z[(s>span[0])&(s<span[1])&(d>=lower)&(d<lower+.3)&(z<110)]
                if len(vals):
                    print(round(lower,2),len(vals),np.quantile(vals,[.1,.5,.9]).round(2))
