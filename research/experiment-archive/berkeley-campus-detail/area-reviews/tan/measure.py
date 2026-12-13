from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
import json
out=Path(__file__).parent
edge='w24024503-e0002'
for label in ['primary_lidar','evaluation_only_lidar']:
 a=np.load('build/wall-observability/'+label+'.npz')[edge]
 s,d,y,c,f,n=a.T
 ok=(c==6)|((c==1)&(f==1)&(n==1))
 near=(c==2)&(d>-.10)&(d<2)
 print(label,len(a),'ground',np.quantile(y[near],[0,.10,.5,.9,1]),flush=True)
 for y0 in np.arange(101,116,.5):
  print(round(y0,2),[np.count_nonzero(ok&(y>=y0)&(y<y0+.5)&(d>=x)&(d<x+.25))
                     for x in [-2.60,-1.85,-1.5,-.75,-.25,0,.25,.50]],flush=True)
 base=Image.new('RGB',(1270,800),'#fafafa')
 draw=ImageDraw.Draw(base)
 def xy(x,y):
  return 50+x*54,760-(y-99.)*47
 for s0 in range(0,23):
  x0=xy(s0,99)[0]
  draw.line((x0,25,x0,760),fill='#dfd9d3')
  draw.text((x0,765),str(s0),fill='black')
 for h in np.arange(99,115):
  y0=xy(0,h)[1]
  draw.line((50,y0,1250,y0),fill='#dfd9d3')
  draw.text((0,y0),str(h),fill='black')
 for lohi,color in [((-3,-2.65),'#637578'),((-2.65,-2.30),'#1865a0'),
                    ((-2.30,-1.4),'#633886'),((-1.4,-.2),'#7b6b06'),((-.2,.35),'#cc552b'),((.35,1.00),'#39a322')]:
  mask=ok&(d>=lohi[0])&(d<lohi[1])&(y>=99)&(y<114.45)
  for x0,y0 in zip(*xy(s[mask],y[mask])):
   draw.ellipse((x0-1.5,y0-1.5,x0+1.5,y0+1.5),fill=color)
 base.save(out/f'{label}-facade.png')
