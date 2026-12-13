from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
root=Path("build/berkeley-campus-detail/ground-facade-pilot")
key="w24024508-e0001"
raw=np.load("build/wall-observability/primary_lidar.npz")[key]
s,d,y,c,_,_=raw.T
img=Image.new("RGB",(1400,900),"white"); draw=ImageDraw.Draw(img)
area=(s>3)&(s<52)&(d>-3)&(d<3)&(y>93)&(y<111)
for idx in [0,1]:
 left=35+680*idx; bottom=825; w=635; h=765
 lo,hi=(-3,3) if not idx else (13,41)
 x=d if not idx else s
 for elevation in range(94,112):
  p=int(bottom-(elevation-93)/18*h); draw.line((left,p,left+w,p),fill="#dedede"); draw.text((left+3,p-14),str(elevation),fill="#111111")
 for station in range(lo,hi+1):
  p=int(left+(station-lo)/(hi-lo)*w); draw.line((p,bottom-h,p,bottom),fill="#eeeeee"); draw.text((p,bottom+8),str(station),fill="#111111")
 mask=area if not idx else area&(abs(d)<.55)&(s>=lo)&(s<=hi)
 xy=np.column_stack((left+(x[mask]-lo)/(hi-lo)*w,bottom-(y[mask]-93)/18*h))
 for a,b in xy:
  draw.point((int(a),int(b)),fill="#1664bc")
 draw.text((left,855),"Exterior offset (m) vs NAVD88" if not idx else "Station along wall (m) vs NAVD88 with abs(offset)<0.55",fill="#111111")
img.save(root/"bancroft-survey-profile.png")
for lo,hi in [(24,32),(25,31),(26,30),(27,29)]:
 mask=(s>=lo)&(s<=hi)&(y>=94)&(y<=98)&(d>=-1.2)&(d<=4)
 print(lo,hi)
 for j in np.arange(-1,4,.4):
  z=y[mask&(d>=j)&(d<j+.4)]
  if len(z):
   print(round(j,2),len(z),np.round(np.quantile(z,[.2,.5,.8,.95]),3))
