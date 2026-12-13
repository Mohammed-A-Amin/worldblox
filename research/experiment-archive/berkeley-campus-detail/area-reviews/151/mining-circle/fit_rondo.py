"""Recover the Rondo II ring axes from the 2021 sample of stainless steel returns."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares

here=Path(__file__).resolve().parent
known=json.loads((here/'map-controls.json').read_text())
centre=np.r_[known['center'][0],105.6,known['center'][1]]
rng=np.random.default_rng(151)
data=np.load(here/'CA_AlamedaCo_3_2021.npy')[:,[0,2,1]]-centre
region=(np.linalg.norm(data[:,[0,2]],axis=1)<4.7)&(data[:,1]>.32)&(data[:,1]<4.6)
all_points=data[region]
active=all_points.copy()
rings=[]

def distances(points,params):
    c,n,r=params[:3],params[3:6],params[6]
    n=n/np.linalg.norm(n)
    d=points-c
    depth=d@n
    radius=np.sqrt(np.maximum(0, np.einsum('ij,ij->i',d,d)-depth**2))
    return np.sqrt((radius-r)**2+depth**2)

def solve(points,guess):
    return least_squares(lambda i:distances(points,i),guess,loss='soft_l1',f_scale=.036,
                         max_nfev=160).x

def random_models(active):
    sets=active[rng.integers(len(active),size=(12000,3))]
    v=sets[:,1]-sets[:,0]; w=sets[:,2]-sets[:,0]
    normal=np.cross(v,w); norm=np.linalg.norm(normal,axis=1)
    good=norm>.16
    a=sets[good,0];v=v[good];w=w[good];n=normal[good];nn=norm[good]
    vv=np.sum(v*v,axis=1)[:,None];ww=np.sum(w*w,axis=1)[:,None]
    c=a+(vv*np.cross(w,n)+ww*np.cross(n,v))/(2*(nn*nn)[:,None])
    r=np.linalg.norm(c-a,axis=1)
    ok=(r>.72)&(r<2.75)&(np.linalg.norm(c[:,[0,2]],axis=1)<3.6)&(c[:,1]>1)&(c[:,1]<3.8)
    return np.c_[c[ok],n[ok]/nn[ok,None],r[ok]]

for attempt in range(8):
    if len(active)<20:break
    winner=None; score=0
    for _ in range(12):
        proposals=random_models(active)
        for batch in np.array_split(proposals,24):
            pts=active[None]-batch[:,None,:3]
            axial=np.einsum('ijk,ik->ij',pts,batch[:,3:6])
            rad=np.sqrt(np.maximum(0,np.einsum('ijk,ijk->ij',pts,pts)-axial**2))
            near=(rad-batch[:,6,None])**2+axial**2<.105**2
            sizes=near.sum(axis=1); i=np.argmax(sizes)
            if sizes[i]>score:
                score=sizes[i];winner=batch[i]
    if score<16:break
    chosen=distances(active,winner)<.115
    fitted=solve(active[chosen],winner)
    d=distances(active,fitted)
    chosen=d<.135
    fitted=solve(active[chosen],fitted)
    fitted[3:6]/=np.linalg.norm(fitted[3:6])
    d=distances(active,fitted)
    keep=d<.129
    vec=active[keep]-fitted[:3]
    sector=trimesh_angles=None
    nz=fitted[3:6]
    ax=np.cross(nz,[0,1,0] if abs(nz[1])<.9 else [1,0,0]); ax/=np.linalg.norm(ax)
    az=np.cross(nz,ax)
    phases=np.arctan2(vec@az,vec@ax)
    sector=np.histogram(phases,bins=np.linspace(-np.pi,np.pi,13))[0]
    print('ring',len(rings),len(vec),np.round(fitted,3), 'sectors',sector,'distance quantiles',np.round(np.quantile(d[keep],[.1,.5,.9]),4),flush=True)
    rings.append(fitted)
    active=active[~keep]

reference=np.load(here/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npy')[:,[0,2,1]]-centre
mask=(np.linalg.norm(reference[:,[0,2]],axis=1)<4.7)&(reference[:,1]>.32)&(reference[:,1]<4.6)
reference=reference[mask]
for label, points in [('primary',all_points),('reference',reference)]:
    d=np.min([distances(points,r) for r in rings],axis=0)
    print(label,len(d),np.quantile(d,[0,.25,.5,.75,.9,1]),(d<.13).sum(),flush=True)
print('unassigned primary',len(active),flush=True)
(here/'rondo-fit.json').write_text(json.dumps({'metric_origin':centre.tolist(),'ring_axes':[r.tolist() for r in rings]},indent=2))
