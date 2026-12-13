from pathlib import Path
from PIL import Image,ImageDraw
import json,hashlib
b=Path('build/eth3d-facade');p=Path('research/transfer/eth3d-facade')
assert (p/'sealed-geometries.json').is_file()
for group in ('a','b'):
 split=json.loads((p/f'{group}-split.json').read_text())
 jpg=b/'facade/images/dslr_images_undistorted'/split['evaluation_image']
 im=Image.open(jpg).convert('RGB');im.thumbnail((1000,1000),Image.Resampling.LANCZOS)
 im.save(b/f'{group}-heldout.jpg',quality=95,subsampling=0)
 d=ImageDraw.Draw(im,'RGBA');w,h=im.size
 for x in range(0,w,25): 
  d.line((x,0,x,h),fill=(180,65,255,100 if x%100==0 else 45))
  if x%50==0: d.text((x+2,4),str(x),fill='yellow',stroke_width=1,stroke_fill='black')
 for y in range(0,h,25):
  d.line((0,y,w,y),fill=(180,65,255,100 if y%100==0 else 45))
  if y%50==0: d.text((4,y+1),str(y),fill='yellow',stroke_width=1,stroke_fill='black')
 d.rectangle((0.1*w,0.1*h,0.9*w,0.9*h),outline='orange',width=2)
 im.save(b/f'{group}-coords.jpg',quality=95)
