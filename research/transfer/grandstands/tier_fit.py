"""Find repeated outdoor seating tiers in footprint-aligned laser cross-sections."""
import numpy as np


def profile(x,z):
    # Each transverse bin votes once, independent of local flight density.
    bins=np.floor(x/.05).astype(int)
    centers=[]; heights=[]
    for b in np.unique(bins):
        values=z[bins==b]
        if len(values)>=3:
            centers.append((b+.5)*.05)
            heights.append(np.median(values))
    x=np.array(centers);z=np.array(heights)
    if len(x)<72 or np.max(np.diff(x))>.25:
        return None
    slope,h=np.polyfit(x,z,1)
    if not .18<abs(slope)<.95:
        return None
    plain=np.median(abs(z-(slope*x+h)))
    best=None
    for width in np.arange(.56,1.21,.02):
        phase=np.linspace(0,width,21,endpoint=False)
        levels=np.floor((x[None,:]-phase[:,None])/width)
        center=levels-levels.mean(axis=1)[:,None]
        rise=(center@(z-z.mean()))/(center**2).sum(axis=1)
        intercept=np.median(z-rise[:,None]*levels,axis=1)
        err=abs(z-(intercept[:,None]+rise[:,None]*levels))
        scores=np.mean(np.minimum(err,.3),axis=1)
        k=np.argmin(scores)
        if best is None or scores[k]<best[0]:
            best=(scores[k],width,phase[k],rise[k],intercept[k],np.median(err[k]))
    _,width,phase,rise,base,med=best
    if med>.095 or med>plain*.8 or not .12<abs(rise)<.8:
        return None
    return width,phase,rise,base


def regions(uv,p):
    selected=p[:,3]==p[:,4]
    groups=np.floor(uv/[8.,5.]).astype(int)
    order=np.lexsort((groups[:,1],groups[:,0]))
    runs=np.split(order,1+np.flatnonzero(np.any(np.diff(groups[order],axis=0),axis=1)))
    for indices in runs:
        i,j=groups[indices[0]]
        idx=indices[selected[indices]]
        if len(idx)<500:
            continue
        # Require observations across the length as well as the depth of the block.
        if np.ptp(uv[idx,0])<7.3 or np.ptp(uv[idx,1])<4.7:
            continue
        result=profile(uv[idx,1]-j*5,p[idx,2])
        if result is not None:
            yield int(i),int(j),result


def tread_plane(uv,z,u,v,profile):
    """Fit shared tread tilt from bin medians, keeping riser discontinuities."""
    width,phase,rise,base=profile
    t=(uv[:,1]-v-phase)/width
    frac=t-np.floor(t)-.5
    along=uv[:,0]-u-4
    residual=z-base-rise*np.floor(t)
    groups=np.floor(along+4).astype(int)*10+np.minimum(9,((frac+.5)*10).astype(int))
    samples=[]
    for group in np.unique(groups):
        ids=groups==group
        if ids.sum()>=5:
            samples.append([np.median(along[ids]),np.median(frac[ids]),1,np.median(residual[ids])])
    if len(samples)<35:
        return np.zeros(3)
    a=np.array(samples)
    keep=np.ones(len(a),dtype=bool)
    for _ in range(3):
        model=np.linalg.lstsq(a[keep,:3],a[keep,3],rcond=None)[0]
        err=abs(a[:,:3]@model-a[:,3])
        keep=err<max(.04,2.5*np.median(err))
        if keep.sum()<20:
            return np.zeros(3)
    if abs(model[0])>.10 or abs(model[1])>abs(rise):
        return np.zeros(3)
    return model


def wins(points, aligned, old_heights, u, v, train, margin):
    check=~train & np.isfinite(old_heights)
    if train.sum()<250 or check.sum()<100:
        return False
    model=profile(aligned[train,1]-v,points[train,2])
    if model is None:
        return False
    width,phase,rise,base=model
    tilt=tread_plane(aligned[train],points[train,2],u,v,model)
    position=(aligned[check,1]-v-phase)/width
    levels=np.floor(position)
    stairs=base+rise*levels+(aligned[check,0]-u-4)*tilt[0]+(position-levels-.5)*tilt[1]+tilt[2]
    slope=base+rise*(position-.5)
    heights=points[check,2]
    err=np.median(abs(stairs-heights))
    return err+margin<np.median(abs(old_heights[check]-heights)) and err<np.median(abs(slope-heights))

def promote(points, aligned, old_heights, u, v, spatial=False):
    strips,counts=np.unique(points[:,5],return_counts=True)
    if len(strips)>=2:
        train=points[:,5]==strips[np.argmax(counts)]
        if wins(points,aligned,old_heights,u,v,train,.05):
            return True
    if not spatial:
        return False
    even=(np.floor((aligned[:,0]-u)/2).astype(int)%2)==0
    return all(wins(points,aligned,old_heights,u,v,train,.50) for train in (even,~even))


def bank(points, aligned, old_heights, u, v):
    design=np.column_stack((aligned[:,0]-u-4,aligned[:,1]-v-2.5,np.ones(len(points))))
    heights=points[:,2]
    def fit(mask):
        kept=mask.copy()
        for _ in range(3):
            model=np.linalg.lstsq(design[kept],heights[kept],rcond=None)[0]
            err=abs(design@model-heights)
            kept=mask & (err<max(.15,2.5*np.median(err[mask])))
        return model
    even=np.floor((aligned[:,0]-u)/2).astype(int)%2==0
    for train in (even,~even):
        check=~train & np.isfinite(old_heights)
        if train.sum()<100 or check.sum()<100:return None
        model=fit(train)
        err=np.median(abs(design[check]@model-heights[check]))
        if err>.2 or err+.5>=np.median(abs(old_heights[check]-heights[check])):return None
    return fit(np.ones(len(points),dtype=bool))
