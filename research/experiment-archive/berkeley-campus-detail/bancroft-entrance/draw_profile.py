"""Make a compact evidence plot from the common entrance section."""

from pathlib import Path
import ast
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
grade = json.loads((HERE/"validation.json").read_text())
sections = grade["replay"]["profiles"]
raw = np.load(HERE/"old-points.npy")
held = raw[(abs(raw[:,0]-27.5)<.65)&(raw[:,1]>=1.4)&(raw[:,1]<8.35)
           &(raw[:,2]>93.95)&(raw[:,2]<95.5)&(raw[:,3]==raw[:,4])]
old = ast.literal_eval((HERE/"inspect.log").read_text().split("Profile 27.5\nwalking ",1)[1].splitlines()[0])

w,h=1600,860
im=Image.new("RGB",(w,h),"#f7f8f6")
draw=ImageDraw.Draw(im)
FONT="/System/Library/Fonts/Helvetica.ttc"
title=ImageFont.truetype(FONT,42)
subtitle=ImageFont.truetype(FONT,26)
body=ImageFont.truetype(FONT,21)
small=ImageFont.truetype(FONT,17)
draw.text((48,38),"Bancroft Library east entrance",font=title,fill="#152422")
draw.text((48,98),"Historical survey check for the reconstructed stair profile",font=subtitle,fill="#425550")

img=Image.open(HERE.parent/"ground-facade-pilot/bancroft-bci.jpg").convert("RGB")
img=ImageOps.fit(img,(705,482),centering=(.49,.62))
im.paste(img,(48,174))
draw.text((48,672),"Ground photo showing the two flights, cheek walls and three rails",font=body,fill="#283a33")
draw.text((48,708),"Reference from the Bancroft Library project page",font=small,fill="#54635e")

x0,x1,y0,y1=862,1518,200,615
def screen(d,z):
    return x0+(d/8.5)*(x1-x0), y1-(z-93.95)/(95.45-93.95)*(y1-y0)
for z in (94.0,94.25,94.5,94.75,95.0,95.25):
    _,py=screen(0,z)
    draw.line((x0,py,x1,py),fill="#e0e7e2",width=2)
    draw.text((799,py-10),f"{z:.2f}",font=small,fill="#4b5c53")
for d in range(9):
    x,_=screen(d,93.95)
    draw.line((x,y0,x,y1),fill="#e0e7e2",width=2)
    draw.text((x-4,y1+11),str(d),font=small,fill="#4b5c53")
draw.line((x0,y0,x0,y1,x1,y1),fill="#354d45",width=2)
for p in held:
    x,y=screen(p[1],p[2])
    draw.ellipse((x-3.5,y-3.5,x+3.5,y+3.5),fill="#243e9c")
draw.line([screen(d,z) for d,z in zip(np.arange(0,8.401,.2),old)],fill="#a05631",width=4)
treads=[]
for _,_,d0,d1,z in sections:
    treads.extend([screen(d0,z),screen(d1,z)])
draw.line(treads,fill="#087959",width=5)
draw.text((x0,157),"Survey elevation in metres",font=body,fill="#203630")
draw.text((x0+130,y1+47),"Distance outward from the east wall in metres",font=body,fill="#203630")
for i,(txt,col) in enumerate((("Prior native section","#a05631"),("Rebuilt tread profile","#087959"),("Independent 2018 LiDAR","#243e9c"))):
    x=x0+(i%2)*320
    y=707+(i//2)*34
    draw.line((x,y+12,x+32,y+12),fill=col,width=5)
    draw.text((x+42,y),txt,font=body,fill="#263b35")
draw.text((48,792),"Held-out elevation error across 65 returns fell from 13.8 cm to 7.1 cm",font=subtitle,fill="#152422")
draw.text((984,800),"The point plot shows returns nearest the center section.",font=small,fill="#54635e")
im.save(HERE/"entrance-profile.png")
