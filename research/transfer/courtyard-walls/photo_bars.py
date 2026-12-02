"""Locate central sash bars from their brightness relative to adjacent panes."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

cache=Path('.cache/courtyard-plan')
# Outer aperture boxes were marked by hand. Side margins omit trim and masonry.
boxes={'life-ishi.jpg':[(514,212,538,244)],'history-ishi.jpg':[(209,344,240,382),(134,343,169,382)]}
result={}
for file,items in boxes.items():
    image=np.asarray(Image.open(cache/file).convert('L'),dtype=float)
    windows=[]
    for x,y,X,Y in items:
        crop=image[y:Y+1,x:X+1]
        rows=[]
        for view in (crop,crop.T):
            height,width=view.shape
            dx=max(2,round(width*.11))
            scan=view[round(height*.2):round(height*.77)]
            candidates=np.arange(round(.32*width),round(.68*width))
            signal=scan[:,candidates]-(scan[:,candidates-dx]+scan[:,candidates+dx])/2
            score=np.median(signal,axis=0)
            best=int(score.argmax())
            rows.append(dict(fraction=float(candidates[best]/(width-1)),contrast_gray=float(score[best])))
        windows.append(dict(box=[x,y,X,Y],vertical=rows[0],horizontal=rows[1]))
    result[file]=windows
print(json.dumps(result,indent=2))
