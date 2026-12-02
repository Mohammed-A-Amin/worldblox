"""Recover missed openings using two same-column exemplars and blank-wall controls."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def recover(gray,windows,scale,ceiling):
    floors=[]
    for r in sorted(windows,key=lambda r:r["high"]):
        if not floors or r["high"]-np.median(floors[-1])>.8:
            floors.append([])
        floors[-1].append(r["high"])
    levels=[np.median(f) for f in floors if len(f)>=3]
    columns={}
    for r in windows:
        columns.setdefault((r["bay"],r["left"],r["right"]),[]).append(r)
    result=[]
    controls=[]
    for (_,left,right),examples in columns.items():
        if len(examples)<3:
            continue
        x,X=round(left*scale)-4,round(right*scale)+4
        height=round(scale*np.median([r["high"]-r["low"] for r in examples]))
        margin=5
        def row(z):
            return round((ceiling-z)*scale)
        def locate(z):
            mid=row(z)
            search=gray[mid-margin-10:mid+height+margin+11,x:X]
            scores=[]
            for e in examples:
                y=row(e["high"])
                patch=gray[y-margin:y+height+margin+1,x:X]
                scores.append(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)[:,0])
            # Require two different storeys to match at the same offset.
            second=np.sort(scores,axis=0)[-2]
            best=int(second.argmax())
            return float(second[best]),mid-10+best
        # Place controls on the wall between consecutive storeys.
        blanks=[locate((a+b)/2)[0] for a,b in zip(levels,levels[1:])]
        controls.extend(blanks)
        for level in levels:
            if any(abs(e["high"]-level)<.8 for e in examples):
                continue
            score,y=locate(level)
            if score<max(.58,max(blanks)+.10):
                continue
            z=ceiling-y/scale
            result.append(dict(examples[0],high=z,low=z-height/scale,
                               template_score=score,blank_max=max(blanks)))
    return result,controls


def main(folder,out):
    data=json.loads((folder/"windows.json").read_bytes())
    gray=cv2.imread(str(folder/"rectified.jpg"),cv2.IMREAD_GRAYSCALE)
    wins=data["windows"]
    hidden=wins[::5]
    predictions,_=recover(gray,[r for i,r in enumerate(wins) if i%5],24,146)
    matches=[min((abs(p["high"]-r["high"]) for p in predictions if
                  p["bay"]==r["bay"] and p["left"]==r["left"]),default=999) for r in hidden]
    recovered,controls=recover(gray,wins,24,146)
    data["recovery"]=dict(held=len(hidden),within_25cm=sum(d<.25 for d in matches),
                          negative_controls=len(controls),added=len(recovered))
    data["windows"]=wins+recovered
    out.mkdir(parents=True,exist_ok=True)
    (out/"windows.json").write_text(json.dumps(data,indent=2)+"\n")
    overlay=cv2.imread(str(folder/"rectified.jpg"))
    for r in recovered:
        cv2.rectangle(overlay,(round(r["left"]*24),round((146-r["high"])*24)),
                      (round(r["right"]*24),round((146-r["low"])*24)),(50,200,55),2)
    cv2.imwrite(str(out/"added.jpg"),overlay)
    print(data["recovery"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
