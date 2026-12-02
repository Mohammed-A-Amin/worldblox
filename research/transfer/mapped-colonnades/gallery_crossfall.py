"""Test separately measured inner and outer gallery elevations against withheld survey returns."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString

from returns_fit import extract
from worldblox.grid import Grid


def profiles(p,uv,r):
    axis,across=uv.T
    stations=np.linspace(0,r['length_m'],1+int(np.ceil(r['length_m']/2)))
    inner=[]; outer=[]
    edge=r['edge_m']
    for s in stations:
        near=abs(axis-s)<3.
        edge_z=p[near & (abs(across-edge)<.25),2]
        if len(edge_z)<8:
            continue
        outer.append([s,np.median(edge_z)])
        for offset in np.arange(0,edge-.38,.1):
            obs=p[near & (abs(across-offset)<.2),2]
            if len(obs)>=8 and np.ptp(np.quantile(obs,[.2,.8]))<.06:
                inner.append([s,offset,np.median(obs)])
                break
    if min(len(inner),len(outer))<3:
        return None
    return np.array(inner),np.array(outer)


def predict(uv,r,profile):
    inn,out=profile
    s,x=uv.T
    y=np.interp(s,inn[:,0],inn[:,2])
    off=np.interp(s,inn[:,0],inn[:,1])
    lip=np.interp(s,out[:,0],out[:,1])
    frac=np.clip((x-off)/(r['edge_m']-off),0,1)
    return y*(1-frac)+lip*frac


def grade(data,r):
    start=np.array(r['start']);basis=np.array(r['basis'])
    p=data[(abs(data[:,2]-r['floor_m'])<.6) & (data[:,3]==data[:,4])]
    uv=(p[:,:2]-start)@basis
    keep=(uv[:,0]>=0)&(uv[:,0]<=r['length_m'])&(uv[:,1]>=-.8)&(uv[:,1]<=r['edge_m']+.25)
    return p[keep],uv[keep]


def run(folder,datasets, *, preserve_edge=False):
    m=json.loads((folder/'manifest.json').read_bytes());g=Grid(m['bounds_wsen'])
    rows={}
    for f in m['features']:
        for piece in f['pieces']:
            r=piece.get('mapped_colonnade')
            if not r:continue
            a=np.array(r['start']);b=np.array(r['basis'])
            line=LineString([a,a+b[:,0]*r['length_m']])
            clouds=[grade(extract(g,line.buffer(4),d,classes=(0,1,2,6,8),point_source_ids=True),r) for d in datasets]
            p,uv=clouds[0];ref,ref_uv=clouds[1]
            def compare(p,uv,model):
                prev=np.interp(uv[:,0],*np.asarray(r['floor_sections']).T)
                new=predict(uv,r,model)
                if preserve_edge:
                    # Keep the accepted exterior lip profile at and beyond its grading band.
                    margin=.25
                    weight=np.clip((r['edge_m']-margin-uv[:,1])/.35,0,1)
                    new=prev+weight*(new-prev)
                result={}
                for k,mask in [('inner',uv[:,1]<r['edge_m']-.75),('edge',abs(uv[:,1]-r['edge_m'])<.25),('inner_after_5m',(uv[:,0]>5)&(uv[:,1]<r['edge_m']-.75))]:
                    if mask.any():
                        result[k]=dict(n=int(mask.sum()),old_mae_m=float(abs(prev[mask]-p[mask,2]).mean()),
                            new_mae_m=float(abs(new[mask]-p[mask,2]).mean()))
                return result
            model=profiles(p,uv,r)
            assert model is not None
            row=dict(older=compare(ref,ref_uv,model),inner=model[0].tolist(),outer=model[1].tolist(),strips={})
            for strip in np.unique(p[:,5]):
                keep=p[:,5]!=strip
                split=profiles(p[keep],uv[keep],r)
                if split is not None:
                    row['strips'][str(int(strip))]=compare(p[~keep],uv[~keep],split)
            rows[r['way']]=row
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('surveys',nargs=2);parser.add_argument('--preserve-edge',action='store_true')
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.folder,args.surveys,preserve_edge=args.preserve_edge),indent=2)+'\n')
