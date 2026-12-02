"""Recover window rectangles on a rectified facade using repeated horizontal frame edges."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from evans_camera import camera,west_camera


def detect(photo,scans,prefix,out,wall=3,lawn=False,paired=False):
    project,calibration=(west_camera if lawn else camera)(photo,scans,prefix)
    if not lawn and calibration["source_sha1"]!="ca823929af40c8be9c31240b5fc69c48ae7d63bc":
        raise ValueError("Image differs from the registered exposure")
    records=json.loads(scans.read_bytes())["candidates"]
    seq=np.array(next(r["points"] for r in records if r["name"]==prefix.name and r["wall"]==wall))
    primary=np.load(f"{prefix}-0-{wall}.npz")
    st,n,z=(primary[k] for k in ("st","side","z"))
    scale=24
    high=146.
    bays=[]
    for a,b in zip(seq[:-1,0],seq[1:,0]):
        mask=(st>a+.65)&(st<b-.65)&(z>112)&(z<140)
        bins=np.arange(-.5,5.1,.1)
        mode=bins[np.argmax(np.histogram(n[mask],bins)[0])]
        values=n[mask&(abs(n-mode-.05)<.15)]
        bays.append(dict(start=a,end=b,depth=float(np.median(values)),plane_returns=len(values)))
    # Measure how many original image pixels describe one metre in each wall direction.
    # A grazing view can resolve floor spacing while concealing the jambs behind piers.
    for bay in bays:
        station=(bay["start"]+bay["end"])/2
        xy=primary["a"]+station*primary["d"]+bay["depth"]*primary["v"]
        anchor=np.array([xy[0],128.,xy[1]])
        along=np.array([primary["d"][0],0,primary["d"][1]])
        samples=project([anchor,anchor+along,anchor+[0,1,0]])
        jacobian=(samples[1:]-samples[0]).T
        bay["minimum_pixels_per_metre"]=float(np.linalg.svd(jacobian,compute_uv=False)[-1])
    x,y=np.meshgrid(np.arange(0,seq[-1,0]+2,1/scale),np.arange(0,43,1/scale))
    dep=np.interp(x,np.ravel([[b["start"]+.05,b["end"]-.05] for b in bays]),
                   np.repeat([b["depth"] for b in bays],2))
    xy=primary["a"]+x[:,:,None]*primary["d"]+dep[:,:,None]*primary["v"]
    xyz=np.stack([xy[:,:,0],high-y,xy[:,:,1]],axis=-1)
    uv=project(xyz.reshape(-1,3)).reshape(*x.shape,2).astype("float32")
    original=np.asarray(Image.open(photo).convert("RGB"))
    rect=cv2.remap(original,uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR)
    gray=cv2.cvtColor(rect,cv2.COLOR_RGB2GRAY).astype(float)
    dy=np.abs(np.gradient(gray,axis=0))
    dx=np.abs(np.gradient(gray,axis=1))
    records=[]
    for i,bay in enumerate(bays):
        start,end=bay["start"],bay["end"]
        lo,hi=round((start+.6)*scale),round((end-.55)*scale)
        profile=gaussian_filter1d(np.mean(dy[:,lo:hi],axis=1),1.3)
        peaks=find_peaks(profile,prominence=1.5,distance=10)[0]
        for row in peaks:
            if row<37 or row>scale*37:
                continue
            # Find the next horizontal boundary a plausible window height below.
            possibles=peaks[(peaks>row+.85*scale)&(peaks<row+1.8*scale)]
            if len(possibles)!=1:
                continue
            bottom=int(possibles[0])
            inner=gray[row+3:bottom-3,lo:hi]
            above=gray[row-12:row-3,lo:hi]
            below=gray[bottom+3:bottom+12,lo:hi]
            if np.std(inner)<1.4*max(1,np.mean([np.std(above),np.std(below)])):
                continue
            vertical=gaussian_filter1d(np.mean(dx[row+3:bottom-3,lo:hi],axis=0),1.0)
            feature_edges=find_peaks(vertical,prominence=1.2,distance=5)[0]
            # Window side edges can fall close to the search boundary.
            for half in (0,1):
                w=hi-lo
                a=feature_edges[(feature_edges>=half*w/2)&(feature_edges<(half+1)*w/2)]
                if len(a)<2:
                    continue
                left,right=int(a[0]),int(a[-1])
                if (right-left)/scale<1.05:
                    continue
                records.append(dict(bay=i,left=(lo+left)/scale,right=(lo+right)/scale,
                    low=high-bottom/scale,high=high-row/scale,depth=bay["depth"]))
    # Pool repeated jamb lines across storeys, then require visible horizontal
    # boundaries for each individual opening before constructing it.
    proposals=records
    records=[]
    for i,bay in enumerate(bays):
        local=[r for r in proposals if r["bay"]==i]
        rows=[]
        for r in sorted(local,key=lambda r:r["high"],reverse=True):
            if not rows or rows[-1]["low"]-r["high"]>1:
                rows.append(r)
        start,end=bay["start"],bay["end"]
        lo,hi=round((start-.15)*scale),round((end+.15)*scale)
        bands=[np.mean(dx[round((high-r["high"])*scale)+7:round((high-r["low"])*scale)-5,lo:hi],axis=0) for r in rows if 116<r["high"]<142]
        if not bands:
            continue
        response=gaussian_filter1d(np.median(bands,axis=0),1)
        peaks=find_peaks(response,prominence=.65,distance=4)[0]
        normalized=((lo+peaks)/scale-start)/(end-start)
        first=None
        for half in (0,.5):
            left=peaks[(normalized>half+.015)&(normalized<half+.23)]
            right=peaks[(normalized>half+(.27 if paired else .32))&(normalized<half+.48)]
            options=[(response[l]+response[h],l,h) for l in left for h in right if 1.42<(h-l)/scale<2.35]
            if not options:
                continue
            if paired and first is not None:
                # A repeated neighbouring unit supplies a spacing prior; jamb candidates
                # still have to be actual peaks in the image.
                pitch=(end-start)*scale/2
                reference_width=first[1]-first[0]
                options=[(strength*np.exp(-.5*((l-first[0]-pitch)/9)**2
                                          -.5*((h-l-reference_width)/9)**2),l,h)
                         for strength,l,h in options]
            _,left,right=max(options)
            if half==0:
                first=(left,right)
            mids=peaks[(peaks>left+(right-left)*.32)&(peaks<left+(right-left)*.68)]
            mid=int(mids[np.argmax(response[mids])])+lo if len(mids) else None
            left+=lo
            right+=lo
            for r in rows:
                top=round((high-r["high"])*scale)
                bottom=round((high-r["low"])*scale)
                # The uppermost edge on some windows extends past the initial bay crop.
                edges=[np.max(dy[h-4:h+5,left+2:right-2],axis=0) for h in (top,bottom)]
                if min(np.mean(a>2.2) for a in edges)<.55:
                    continue
                records.append(dict(bay=i,left=left/scale,right=right/scale,low=r["low"],high=r["high"],
                                    depth=bay["depth"],mullion=mid/scale if mid else None))
    if lawn:
        # This continuous west elevation has level storeys across adjacent bays.
        records=[r for r in records if any(t["bay"]!=r["bay"] and
                 abs(t["high"]-r["high"])<.55 for t in records)]
    overlay=rect.copy()
    for r in records:
        cv2.rectangle(overlay,(round(r["left"]*scale),round((high-r["high"])*scale)),
                      (round(r["right"]*scale),round((high-r["low"])*scale)),(250,65,21),2)
    out.mkdir(exist_ok=True,parents=True)
    Image.fromarray(rect).save(out/"rectified.jpg",quality=93)
    Image.fromarray(overlay).save(out/"detections.jpg",quality=93)
    (out/"windows.json").write_text(json.dumps(dict(wall=wall,camera=calibration,bays=bays,windows=records),indent=2)+"\n")
    print(len(records),bays)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("photo","scans","prefix","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--wall",type=int,choices=(2,3),default=3)
    parser.add_argument("--lawn",action="store_true")
    parser.add_argument("--paired",action="store_true")
    detect(**vars(parser.parse_args()))
