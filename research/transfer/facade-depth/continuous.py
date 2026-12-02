"""Fit continuous facade planes between observed depth breaks and pool storey relief."""
import numpy as np


def continuous_depth(stations, elevations, base, data, period, flat=False):
    st, z, depth, src = (data[k] for k in ("st","z","side","src"))
    pick = (z>=elevations[0]) & (z<=elevations[-1])
    st,z,depth,src=(v[pick] for v in (st,z,depth,src))
    backs=np.full(len(stations),np.nan)
    for i,x in enumerate(stations):
        nearby=abs(st-x)<.35
        if nearby.sum()>=24 and np.ptp(z[nearby])>=2*period and np.unique(src[nearby]).size>=2:
            backs[i]=np.median(depth[nearby])
    out=base.copy()
    valid=np.flatnonzero(np.isfinite(backs))
    groups=np.split(valid,np.flatnonzero((np.diff(valid)>1)|(abs(np.diff(backs[valid]))>.44))+1)
    used=0
    phases=np.arange(16)/16
    for group in groups:
        if len(group)<2:
            continue
        xs=stations[group]
        fit=np.polyfit(xs,backs[group],1)
        if np.max(abs(np.polyval(fit,xs)-backs[group]))>.35:
            continue
        # Discard the outside half of the two edge bins to avoid mixing adjacent planes.
        near=(st>=xs[0])&(st<=xs[-1])
        h=z[near]; r=depth[near]-np.polyval(fit,st[near])
        profile=np.full(len(phases),np.nan)
        for i,p in enumerate(phases):
            q=abs((h/period-p+.5)%1-.5)<.045
            if q.sum()>=12 and np.unique(np.floor(h[q]/period)).size>=3:
                lo,mid,hi=np.percentile(r[q],[25,50,75])
                if hi-lo<.40:
                    profile[i]=mid
        good=np.isfinite(profile)
        if good.sum()<8:
            continue
        offset=np.interp(elevations/period,phases[good],profile[good],period=1.)
        if flat:
            offset.fill(0)
        pred=np.polyval(fit,xs)[None,:]+offset[:,None]
        out[:,group]=np.where(abs(base[:,group]-pred)<4,np.minimum(base[:,group],pred),base[:,group])
        used+=len(group)
    return out,used
