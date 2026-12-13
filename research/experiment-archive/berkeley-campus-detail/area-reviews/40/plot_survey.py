from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ExifTags
base = Path('build/berkeley-campus-detail/area-reviews/40')
for f in ('commons-0.jpg','commons-1.jpg'):
 p=Image.open(base/f)
 print(f, {ExifTags.TAGS[k]:v for k,v in p.getexif().items() if k in ExifTags.TAGS and k in (271,272,274,306)})
 ef=p.getexif().get_ifd(34665)
 print({ExifTags.TAGS[k]:v for k,v in ef.items() if k in ExifTags.TAGS and k in (37386,36867,41989,41486,41487,41488,40962,40963)})
out=Image.new('RGB',(1240,1160),"white"); draw=ImageDraw.Draw(out)
path=Path('build/wall-observability')
pos=lambda x,z,shift:(55+18*x,shift+510-26*(z-79))
for off,f in enumerate(('primary_lidar','evaluation_only_lidar')):
 raw=np.load(path/(f+'.npz'))['w24024512-e0002']
 shift=off*580+15
 draw.text((10,shift),f,fill=(0,0,0))
 for x in range(0,65,5):
  draw.line((*pos(x,79,shift),*pos(x,98.8,shift)),fill=(225,225,220))
  draw.text(pos(x,78.5,shift),str(x),fill=(55,60,50))
 for z in range(80,99,2):
  draw.line((*pos(0,z,shift),*pos(64,z,shift)),fill=(225,225,220))
  draw.text((18,pos(0,z,shift)[1]),str(z),fill=(55,60,50))
 for select,color in ([(raw[:,1]>=.7,(170,190,158)),((raw[:,1]<-.4),(179,194,232)),((raw[:,1]>=-.4)&(raw[:,1]<.7),(45,51,78)),(raw[:,4]==2,(209,93,71))]):
  for a,b,up,*_ in raw[select]:
   draw.point(pos(a,up,shift),color)
out.save(base/'west-wall-survey.png')
