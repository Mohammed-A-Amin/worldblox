from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
p=Path('build/berkeley-campus-detail/area-reviews/66')
s,d,y,c,f,l=np.load('build/wall-observability/primary_lidar.npz')['w24025438-e0001'].T
def plot(axes,selectors,ranges,desc,name):
 z=Image.new('RGB',(1450,560),'white')
 draw=ImageDraw.Draw(z)
 w,h=1370,460
 left,bottom=50,515
 (xmin,xmax),(ymin,ymax)=ranges
 def project(x,y):
  return left+w*(x-xmin)/(xmax-xmin),bottom-h*(y-ymin)/(ymax-ymin)
 for a in range(0,37,2):
  x,_=project(a,ymin)
  draw.line([x,bottom,x,bottom-h],fill='#dfd9d3')
  draw.text((x,bottom+3),str(a),fill='black')
 for b in np.linspace(ymin,ymax,11):
  _,j=project(0,b)
  draw.line([left,j,left+w,j],fill='#dfd9d3')
  draw.text((0,j-7),str(round(b,2)),fill='black')
 draw.text((10,15),desc,fill='black')
 for (x,y),sel,col in zip(axes,selectors,['#a59175','#1f4c97','#df5e3d','#366b03','#a761cf']):
  keep=sel&(x>=xmin)&(x<=xmax)&(y>=ymin)&(y<=ymax)
  for u,v in zip(*project(x[keep],y[keep])):
   draw.ellipse((u-1.4,v-1.4,u+1.4,v+1.4),fill=col)
 z.save(p/name)
eligible=(c==6)|((c==1)&(f==1)&(l==1))
plot([(s,y)]*5,[
   eligible&(d>=-2.0)&(d<-1.55),
   eligible&(d>=-1.55)&(d<-1.30),
   eligible&(d>=-1.30)&(d<-1.15),
   eligible&(d>=-1.15)&(d<-0.9),
   eligible&(d>=-0.9)&(d<-0.5)
 ],((0,36),(97.0,108.0)),'Station vs elevation | threshold y=97.4 | colors progress toward north from taupe (-2 m), blue, red, green, purple (-0.5 m)','new_section.jpg')
plot([(s,d)]*5,[
   eligible&(y>97)&(y<98.5),
   eligible&(y>=98.5)&(y<100.5),
   eligible&(y>=100.5)&(y<102.5),
   eligible&(y>=102.5)&(y<106.0),
   eligible&(y>=107.4)&(y<107.7)
 ],((0,36),(-3.0,1.0)),'Station vs outward depth | colors progress upward from taupe 97.0m, blue 98.5, red 100.5, green 102.5, purple 107.4','new_plane.jpg')
