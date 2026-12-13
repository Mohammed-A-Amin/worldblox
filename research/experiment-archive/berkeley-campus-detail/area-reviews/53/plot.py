from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

img=Image.new("RGB",(1500,950),"white")
draw=ImageDraw.Draw(img)
for row,file in enumerate(sorted(Path(".").glob("*.npz"))):
    p=np.load(file)["points"]
    q=p[(p[:,1]>-.6)&(p[:,1]<4)&(p[:,2]>87)&(p[:,2]<110)]
    for col,(i,j,x0,x1,y0,y1) in enumerate(((0,2,-2,30,88,107),(1,2,-1,4,88,107),(0,1,-2,30,-.6,4))):
        x,y=25+col*500,35+row*470
        sx,sy=450/(x1-x0),390/(y1-y0)
        def pix(u,v):
            return (x+(u-x0)*sx,y+(y1-v)*sy)
        for a in np.arange(np.ceil(x0),x1,1):
            draw.line([pix(a,y0),pix(a,y1)],fill="#d0d0d0")
            draw.text(pix(a,y0),str(int(a)),fill="black")
        for b in np.arange(np.ceil(y0),y1,1):
            draw.line([pix(x0,b),pix(x1,b)],fill="#d0d0d0")
            draw.text(pix(x0,b),str(int(b)),fill="black")
        draw.text((x,y-17),f"{file.stem} ({i},{j})",fill="black")
        for pt in q:
            if x0<pt[i]<x1 and y0<pt[j]<y1 and (col!=2 or 94<pt[2]<103):
                u,v=pix(pt[i],pt[j])
                r=int(np.clip((pt[2]-94)*255/9,0,255)) if col==2 else int(np.clip(pt[1]*255/3,0,255))
                draw.point((u,v),fill=(r,60,255-r))
img.save("returns.png")
