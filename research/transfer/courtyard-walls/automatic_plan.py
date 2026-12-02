"""Trace the white court boundary; search for repeated wall symbols relative to that edge."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

from worldblox.export import write_json


def bands(image, boundary, length, outward):
    """Vote across parallel ink strokes so text separated from the wall is ignored."""
    span=len(boundary)
    scale=span/length
    rows=np.arange(span)
    observations=[]
    for step in range(1,round(scale*.55)+1):
        ink=image[boundary+outward*step,rows]<100
        edges=np.diff(np.r_[False,ink,False].astype(int))
        starts=np.flatnonzero(edges==1); ends=np.flatnonzero(edges==-1)
        for start,end in zip(starts,ends):
            if .75*scale<=end-start<=2.2*scale:
                observations.append((start,end,step))
    winners=[]
    for start,end,step in observations:
        agreeing=[(a,b,h) for a,b,h in observations if max(abs(a-start),abs(b-end))<.17*scale]
        # Symbols persist across the center stroke or repeat at opposite edges.
        if len({h for _,_,h in agreeing})<3:continue
        winners.append((len(agreeing),np.median([a for a,_,_ in agreeing]),np.median([b for _,b,_ in agreeing])))
    accepted=[]
    for _,a,b in sorted(winners,reverse=True):
        if any(b>lo and a<hi for lo,hi in accepted):continue
        # Double wall outlines also create lengthwise runs in the gaps. A window
        # has an extra central stroke between its two jamb outlines.
        mid=np.round(np.linspace(a+.3*(b-a),b-.3*(b-a),5)).astype(int)
        offsets=np.arange(1,round(scale*.53)+2)
        stripes=image[boundary[mid,None]+outward*offsets,mid[:,None]]<100
        runs=np.sum(np.diff(np.pad(stripes.astype(int),((0,0),(1,1))),axis=1)==1,axis=1)
        if np.median(runs)>=3:accepted.append((a,b))
    return (np.asarray(sorted(accepted)).reshape(-1,2)/scale).tolist()


def detect(image,lengths):
    _,labels,stats,_=cv2.connectedComponentsWithStats((image>160).astype('uint8'),connectivity=4)
    candidates=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (x>0 and y>0 and x+w<image.shape[1] and y+h<image.shape[0]
                and .7<w/h<1.4 and area/(w*h)>.94):
            candidates.append((area,i))
    if not candidates:
        return dict(court_xywh_px=None,walls={})
    _,i=max(candidates)
    x,y,w,h,_=stats[i]
    mask=labels[y:y+h,x:x+w]==i
    result={}
    for name,array,wall,sign in [
        ('south',image[:,x:x+w],mask.argmax(axis=0)+y,-1),
        ('north',image[:,x:x+w],y+h-1-mask[::-1].argmax(axis=0),1),
        ('east',image.T[:,y:y+h],mask.argmax(axis=1)+x,-1),
        ('west',image.T[:,y:y+h],x+w-1-mask[:,::-1].argmax(axis=1),1)]:
        result[name]=dict(symbols_m=bands(array,wall,lengths[name],sign),length=lengths[name])
    return dict(court_xywh_px=list(map(int,(x,y,w,h))),walls=result)


if __name__=='__main__':
    cache=Path('.cache/courtyard-plan')
    edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
    lengths={side:edges[f'r18934-e00{edge}']['length_m'] for side,edge in [('south',29),('west',28),('north',31),('east',30)]}
    result={level:detect(cv2.imread(str(cache/f'{level.lower()}4400.png'),0),lengths) for level in 'CDE'}
    write_json(Path(__file__).with_name('automatic-plan.json'),dict(levels=result,source_sha256=hashlib.sha256((cache/'guide.pdf').read_bytes()).hexdigest()))
    for level,data in result.items():print(level,{k:len(v['symbols_m']) for k,v in data['walls'].items()})
