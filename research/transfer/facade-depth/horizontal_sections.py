"""Fit horizontal wall recesses between observed stations on two primary flight strips."""
import numpy as np
import trimesh
from shapely.geometry import Polygon
from worldblox.experiment import mesh_heights


def sections(shell,data,require_flanks=False):
    length=np.linalg.norm(data['a']-data['b'])
    x,z,y,strip=(data[k] for k in ('st','z','side','src'))
    step=.5
    xs=np.arange(1.,length-1.,1.)
    hs=np.arange(np.ceil(shell.bounds[0,2])+2,shell.bounds[1,2]-1,step)
    if len(xs)<5 or not len(hs):return [],[]
    gx,gh=np.meshgrid(xs,hs)
    base=mesh_heights(shell,np.c_[gx.ravel(),gh.ravel()]).reshape(gx.shape)
    # Partition returns once instead of scanning the full wall for each probe.
    i=np.floor(x-.5).astype(int);j=np.floor((z-hs[0])/step+.5).astype(int)
    inside=(i>=0)&(i<len(xs))&(j>=0)&(j<len(hs))
    ids=np.flatnonzero(inside)
    if not len(ids):return [],[]
    key=j[ids]*len(xs)+i[ids];order=np.argsort(key)
    groups=np.split(ids[order],np.where(np.diff(key[order]))[0]+1)
    fitted=np.full(gx.shape,np.nan)
    for g in groups:
        if len(g)<5 or np.ptp(z[g])<.14:continue
        q=np.quantile(y[g],[.15,.50,.85])
        if q[2]-q[0]>.25:continue
        if len(np.unique(strip[g]))<2:continue
        a,b=j[g[0]],i[g[0]]
        if .18<base[a,b]-q[1]<2.5:fitted[a,b]=q[1]
    pieces=[];report=[]
    for row,height in enumerate(hs):
        indices=np.flatnonzero(np.isfinite(fitted[row]))
        # No interpolation over a missing station. Abrupt depths terminate a run.
        gaps=(np.diff(indices)>1)|(abs(np.diff(fitted[row,indices]))>.22)
        for region in np.split(indices,np.flatnonzero(gaps)+1):
            if len(region)<5:continue
            stations=xs[region];values=fitted[row,region]
            coef=np.polyfit(stations,values,1)
            if np.max(abs(np.polyval(coef,stations)-values))>.15:continue
            a,b=stations[[0,-1]]
            back=np.polyval(coef,[a,b])
            if require_flanks:
                bounded=True
                for offset in (-.75,.75):
                    center=height+offset
                    use=(x>=a)&(x<=b)&(abs(z-center)<.5)
                    if not use.any():
                        bounded=False
                        break
                    original=mesh_heights(shell,np.c_[x[use],z[use]])
                    near=abs(y[use]-original)<.25
                    on_back=abs(y[use]-np.polyval(coef,x[use]))<.25
                    stations_hit=len(np.unique(np.floor(x[use][near])))
                    if (near.sum()<=on_back.sum() or stations_hit<3 or
                            len(np.unique(strip[use][near]))<2):
                        bounded=False
                        break
                if not bounded:continue
            ext=float(np.max(base[row,region])+.1)
            cross=Polygon([(a,back[0]),(b,back[1]),(b,ext),(a,ext)])
            cutter=trimesh.creation.extrude_polygon(cross,height=step)
            cutter.apply_translation([0,0,height-step/2])
            pieces.append(cutter);report.append(dict(station_m=[a,b],height_m=[height-step/2,height+step/2],
                back_depth_m=back.tolist(),measured_cells=len(region)))
    return pieces,report


def connect_sections(shell,data,rows):
    """Join measured profiles only where intervening heights support the same plane."""
    x,z,y,strip=(data[k] for k in ('st','z','side','src'))
    pieces=[];records=[]
    for i,low in enumerate(rows):
        for high in rows[i+1:]:
            bottom=low['height_m'][1];top=high['height_m'][0]
            if not 2<=top-bottom<=25:continue
            a=max(low['station_m'][0],high['station_m'][0])
            b=min(low['station_m'][1],high['station_m'][1])
            if b-a<2:continue
            back=np.array([np.interp([a,b],row['station_m'],row['back_depth_m']) for row in (low,high)])
            if np.max(abs(back[0]-back[1]))>.5:continue
            use=(x>=a)&(x<=b)&(z>=bottom)&(z<=top)
            pred=np.interp(x[use],[a,b],back.mean(axis=0))
            hit=abs(y[use]-pred)<.25
            intervals=np.minimum(3,np.floor((z[use]-bottom)/(top-bottom)*4).astype(int))
            if any(np.sum(hit&(intervals==j))<3 for j in range(4)):continue
            if len(np.unique(strip[use][hit]))<2:continue
            # Reject a slab that breaches the roof or crosses a shallower portion of this facade.
            gx,gh=np.meshgrid(np.linspace(a,b,int(np.ceil(b-a))+1),np.linspace(bottom,top,int(np.ceil(top-bottom))+1))
            base=mesh_heights(shell,np.c_[gx.ravel(),gh.ravel()])
            line=back.mean(axis=0)
            if not np.isfinite(base).all() or np.any(base-np.interp(gx.ravel(),[a,b],line)<.12):continue
            ext=base.max()+.1
            poly=Polygon([(a,line[0]),(b,line[1]),(b,ext),(a,ext)])
            piece=trimesh.creation.extrude_polygon(poly,height=top-bottom);piece.apply_translation([0,0,bottom])
            pieces.append(piece);records.append(dict(station_m=[a,b],height_m=[bottom,top],primary_agree=int(hit.sum()),primary_total=int(use.sum())))
    return pieces,records
