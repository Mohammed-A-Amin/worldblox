from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
from worldblox.export import write_json

here=Path(__file__).resolve().parent
for name,bounds in [('UCB-E-NL-451.069',(80,90,1720,520)),('UCB-E-NL-451.005',(300,385,1580,770)),('UCB-D-LEVEL-4-PLAN',(160,280,1450,1030)),('UCB-D-SECTION',(150,0,1000,616))]:
 image=Image.open(here/(name+'.jpg')).convert('RGB'); pen=ImageDraw.Draw(image)
 for x in range(0,image.width,40):
  for y in range(0,image.height,40):
   pen.line((x-4,y,x+4,y),fill='magenta');pen.line((x,y-4,x,y+4),fill='magenta')
   if x%80==0 and y%80==0: pen.text((x+4,y+3),f'{x},{y}',fill='magenta')
 image.crop(bounds).save(here/(name+'-grid.jpg'))

walls=Path('build/wall-observability'); registry=json.loads((walls/'edges.json').read_text())['features']
for flight in ('primary_lidar','evaluation_only_lidar'):
 with np.load(walls/(flight+'.npz')) as source:
  for edge in ('w24024349-e0002','w24024349-e0003'):
   pts=source[edge]; print(flight,edge,len(pts))
   for lo in np.arange(96,111,.5):
    p=pts[(pts[:,2]>=lo)&(pts[:,2]<lo+.5)&(abs(pts[:,1])<1.)&np.isin(pts[:,3],[1,6])& (pts[:,4]==1)&(pts[:,5]==1)]
    if len(p)>=3:print(lo,len(p),np.quantile(p[:,1],[.1,.5,.9]).round(2).tolist(),np.quantile(p[:,0],[.1,.5,.9]).round(1).tolist())
