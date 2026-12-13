from merge_checked_native import *
import numpy as np
from collections import defaultdict
from benchmark_native import geometry_columns
import base64
import xml.etree.ElementTree as ET
d=Path(__file__).resolve().parent
b=once(d.parent.parent/'ground-photo-campus-v14-verified')
def geometry(m,row):
    node=ET.fromstring(group_bytes(m,'Geometry',row['key']))
    packed=base64.b64decode(''.join(child.findtext('Properties/string[@name="Value"]') for child in node.findall('Item')))
    return geometry_columns(row,packed)
if __name__=='__main__':
 with open_mapping(b) as m:
  meta=field(m,'manifest')[2]
  rows=index_layout(layout(m))
  grouped=defaultdict(list)
  for k,(_,v) in rows.items():
   if v.get('feature')=='w473599694': grouped[v['wall']].append(v)
  for k,vs in grouped.items():
   a=np.array([v['xyz'] for v in vs])
   print(k,len(vs),np.round(a.min(0),2),np.round(a.max(0),2),np.round(vs[0]['along'],3),[(v['id'],np.round(v['xyz'],2).tolist()) for v in vs if 'Entry' in v['kit']])
  row=next(x for x in meta['meshes'] if x['key']=='mesh_01481')
  w,n,*_=geometry(m,row)
  w=(w+row['center'])*.28
  from PIL import Image,ImageDraw
  img=Image.new('RGB',(900,660),'white')
  draw=ImageDraw.Draw(img)
  def pix(p):return (int(100+(p[0]-229)*11),int(50+(p[-1]+376)*13))
  for t in w:
   draw.polygon([pix(p) for p in t],outline='#ccd4d6')
  for k,vs in grouped.items():
   p=np.array([v['xyz'] for v in vs]); draw.text(pix(np.median(p,axis=0)),k.split('-')[-1],fill='red')
  img.save(d/'footprint.png')
