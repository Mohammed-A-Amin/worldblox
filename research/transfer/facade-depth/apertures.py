"""Locate recurrent gaps between supported facade returns in a station-by-storey grid."""
import numpy as np
from scipy.ndimage import gaussian_filter, label


def openings(data, strip, low, high, period, shoulders=False):
    use=(data["src"]==strip)&(data["z"]>=low)&(data["z"]<=high)
    st,z,n=(data[k][use] for k in ("st","z","side"))
    length=np.linalg.norm(data["b"]-data["a"])
    dx=.2
    bands=32
    x=np.arange(0,length+dx,dx)
    phase=(z%period)/period
    counts=np.histogram2d(phase,st,bins=(np.linspace(0,1,bands+1),x))[0]
    density=gaussian_filter(counts,(1,1),mode=("wrap","nearest"))
    reference=np.percentile(density,75,axis=0)
    low_density=(density<.26*reference)&(reference>2)[None,:]
    groups,count=label(low_density)
    results=[]
    for i in range(1,count+1):
        rows,cols=np.nonzero(groups==i)
        left,right=x[cols.min()],x[cols.max()+1]
        bottom,top=rows.min()/bands,(rows.max()+1)/bands
        if not (.7<right-left<4 and .3<(top-bottom)*period<2.2 and bottom>0 and top<1):
            continue
        if len(rows)<.55*(np.ptp(rows)+1)*(np.ptp(cols)+1):
            continue
        # Estimate the backing depth from actual echoes inside the inferred aperture.
        interior=(st>left+.15)&(st<right-.15)
        inside=interior&(phase>=bottom)&(phase<=top)
        if shoulders:
            # Returns at the lower reveal can survive when the core gives few echoes.
            inside=interior&(phase>=max(bottom-.10,0))&(phase<=min(bottom+.04,top))
        if inside.sum()<5 or len(np.unique(np.floor(z[inside]/period)))<3:
            continue
        backing=np.median(n[inside])
        exterior=interior&((phase<bottom-.08)|(phase>top+.08))
        if exterior.sum()<20:continue
        front=np.median(n[exterior])
        if .12<front-backing<.85 and np.quantile(abs(n[inside]-backing),.6)<.15:
            results.append(dict(left=float(left),right=float(right),bottom=float(bottom),top=float(top),
                                backing=float(backing),front=float(front),echoes=int(inside.sum())))
    return sorted(results,key=lambda r:r["left"])


def paired_recesses(data,low,high,period,shoulders=False,held_stage=None):
    st,z,n,src=(data[k] for k in ("st","z","side","src"))
    select=(z>=low)&(z<=high)
    ids,counts=np.unique(src[select],return_counts=True)
    if len(ids)<2:return []
    ids=ids[np.argsort(counts)[-2:]]
    pairs=[openings(data,i,low,high,period,shoulders) for i in ids]
    result=[]
    for a in pairs[0]:
        matches=[b for b in pairs[1] if max(abs(a[k]-b[k]) for k in ("left","right"))<=.4
                 and abs(a["backing"]-b["backing"])<=.12]
        if len(matches)!=1:continue
        b=matches[0]
        lo=max(a["left"],b["left"]);hi=min(a["right"],b["right"])
        backing=(a["backing"]+b["backing"])/2
        # Extend the no-return core only while observed depths agree with its backing plane.
        center=(st>lo+.15)&(st<hi-.15)&select
        edges=[]
        for strip in ids:
            phase=(z/period)%1
            supported=[]
            for k in range(32):
                inside=center&(src==strip)&(phase>=k/32)&(phase<(k+1)/32)
                if inside.sum()>=3 and abs(np.median(n[inside])-backing)<.13:
                    supported.append(k)
            mid=(max(a["bottom"],b["bottom"])+min(a["top"],b["top"]))/2
            support=[k for k in supported if abs((k+.5)/32-mid)<.24]
            if not support:break
            edges.append((min(support)/32,(max(support)+1)/32))
        if len(edges)<2:continue
        bottom=max(e[0] for e in edges);top=min(e[1] for e in edges)
        if top-bottom<.10:continue
        for stage in range(int(np.floor(low/period)),int(np.ceil(high/period))):
            y0,y1=(stage+bottom)*period,(stage+top)*period
            if y0<low or y1>high:continue
            # Each instance must have locally observed wall around the candidate.
            collar=(st>=lo-.35)&(st<=hi+.35)&(z>=y0-.45)&(z<=y1+.45)
            surrounding=collar & ~((st>=lo)&(st<=hi)&(z>=y0)&(z<=y1))
            if stage != held_stage and any(np.count_nonzero(surrounding&(src==s))<6 for s in ids):continue
            result.append(dict(left=lo,right=hi,low=y0,high=y1,backing=backing,
                               strips=ids.astype(int).tolist()))
    return result
