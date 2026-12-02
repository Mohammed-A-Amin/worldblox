"""Fit repeating diagonal bars from registered facade openings using directional spectra."""
import argparse
from hashlib import sha1
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fftfreq, rfftfreq, rfft2
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.signal import correlate
from shapely.geometry import LineString, box


def fit_patch(patch):
    """Estimate two diagonal families; reserve the ends of each opening for validation."""
    h,w=patch.shape
    y,x=np.indices(patch.shape)
    residual=patch-gaussian_filter(patch,6)
    high=residual/np.maximum(2,np.sqrt(gaussian_filter(residual**2,9)))
    # Use magnitude to track both dark bars on reflections and bright bars on dark panes.
    signal=abs(high)
    signal-=gaussian_filter(signal,12)
    train=(y>=h*.18)&(y<h*.82)
    window=np.hanning(w)*np.hanning(h)[:,None]*train
    freq_x=rfftfreq(1024)
    freq_y=fftfreq(1536)
    spectrum=abs(rfft2(window*signal,s=(1536,1024)))
    families=[]
    for sign in (-1,1):
        # Three to five lattice cells across the aperture; aspect ratio allows tall diamonds.
        valid=(freq_x*w>2.8)&(freq_x*w<5.2)&(freq_y[:,None]*sign>1/(w*.5))&(freq_y[:,None]*sign<1/(w*.19))
        i,j=np.unravel_index(np.argmax(np.where(valid,spectrum,0)),spectrum.shape)
        def coefficient(f,weight):
            return np.sum(weight*signal*np.exp(-2j*np.pi*(f[0]*x+f[1]*y)))
        start=[freq_x[j],freq_y[i]]
        result=minimize(lambda f:-abs(coefficient(f,window)),start,method="Nelder-Mead",
                        options={"xatol":1e-7,"fatol":1e-4})
        f=result.x
        phase=-np.angle(coefficient(f,window))/(2*np.pi)
        phase_dist=abs((f[0]*x+f[1]*y-phase+.5)%1-.5)
        held=~train
        on=signal[held&(phase_dist<.13)].mean()
        off=signal[held&(phase_dist>.30)].mean()
        strength=float(spectrum[i,j]/np.median(spectrum[valid]))
        families.append(dict(f=f.tolist(),phase=phase,held_contrast=float(on-off),spectral_ratio=strength))
    fx,fy=np.abs([r["f"] for r in families]).T
    accepted=(min(r["held_contrast"] for r in families)>.07 and min(r["spectral_ratio"] for r in families)>3
              and np.ptp(fx)/fx.mean()<.13 and np.ptp(fy)/fy.mean()<.1)
    return families,bool(accepted)


def measure(photo,registration):
    if sha1(photo.read_bytes()).hexdigest()!=registration["photo_sha1"]:
        raise ValueError("Photo differs from registered source")
    scale=3
    im=np.asarray(Image.open(photo).convert("L").resize((882*scale,700*scale),Image.Resampling.LANCZOS),float)
    records=[]
    # Entry extents are the existing registration, also used to construct the host panels.
    center=registration["canopy_center_station_m"]
    for index,bay in enumerate(registration["entries"] + [o for o in registration["openings"] if o["row"]=="lower"]):
        a,b=bay["station_m"]
        left,right=[round(430+(s-center)/registration["x_m_per_pixel"]) for s in (a,b)]
        x0,y0=(left+2)*scale,311*scale
        x1,y1=(right-2)*scale,461*scale
        families,ok=fit_patch(im[y0:y1,x0:x1])
        records.append(dict(index=index,candidate="transom" if index<3 else "ordinary_window",
                            independent_pass=ok,families=families,extent=[left,307,right,466],origin=[x0,y0]))
    # A repeated ornament needs at least one clear spectral exemplar and a second
    # matching opening. Evaluate the alignment again on image rows outside the fit.
    seeds=[r for r in records if r["independent_pass"] and min(f["spectral_ratio"] for f in r["families"])>8]
    def patch(record):
        left,_,right,_=record["extent"]
        cx=round((left+right)*scale/2)
        window=im[312*scale:461*scale,cx-57:cx+57]
        high=window-gaussian_filter(window,6)
        return high/np.maximum(2,np.sqrt(gaussian_filter(high*high,9))),cx
    for r in records:
        target,cx=patch(r)
        best=None
        for seed in seeds:
            src,sx=patch(seed)
            template=src[90:-90,9:-9]
            scores=correlate(target[80:-80],template,mode="valid",method="fft")
            dy,dx=np.unravel_index(np.argmax(scores),scores.shape)-np.array([10,9])
            shifted=target[10+dy:len(target)-10+dy,9+dx:target.shape[1]-9+dx]
            ref=src[10:-10,9:-9]
            train=np.corrcoef(ref[80:-80].ravel(),shifted[80:-80].ravel())[0,1]
            held=np.corrcoef(np.r_[ref[:80].ravel(),ref[-80:].ravel()],
                             np.r_[shifted[:80].ravel(),shifted[-80:].ravel()])[0,1]
            if min(train,held)>.35 and (best is None or min(train,held)>best[0]):
                best=(min(train,held),seed,int(cx-sx+dx),int(dy),train,held)
        r.update(accepted=best is not None,segments=[])
        if best is None:
            continue
        _,donor,dx,dy,train,held=best
        r.update(donor=donor["index"],training_correlation=train,held_correlation=held)
        left,top,right,bottom=r["extent"]
        extent=box(left*scale,top*scale,right*scale,bottom*scale)
        x0,y0=np.array(donor["origin"])+[dx,dy]
        for row in donor["families"]:
            fx,fy=row["f"]
            phase=row["phase"]
            corners=np.array(extent.exterior.coords)-[x0,y0]
            ends=corners@np.array([fx,fy])-phase
            for k in range(int(np.ceil(ends.min())),int(np.floor(ends.max()))+1):
                xs=np.array([left*scale,right*scale])
                ys=y0+(k+phase-fx*(xs-x0))/fy
                line=extent.intersection(LineString(np.c_[xs,ys]))
                if line.length>scale and line.geom_type=="LineString":
                    r["segments"].append((np.array(line.coords)/scale).tolist())
    # A seed cannot vouch for its own repetition.
    for r in seeds:
        if not any(v["accepted"] and v["index"]!=r["index"] and v["donor"]==r["index"] for v in records):
            r.update(accepted=False,segments=[])
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("photo","registration","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    records=measure(a.photo,json.loads(a.registration.read_bytes()))
    a.out.write_text(json.dumps(records,indent=2)+"\n")
    for r in records:
        print(r["index"],r["accepted"],len(r["segments"]),
              [(round(f["held_contrast"],2),round(f["spectral_ratio"],1)) for f in r["families"]])
