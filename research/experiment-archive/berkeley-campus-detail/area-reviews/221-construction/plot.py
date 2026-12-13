"""Plot surveyed elevations in the mapped west-entrance frame."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
here = Path(__file__).parent
data = np.load(here / "CA_AlamedaCo_3_2021.npz")
s,d = data["positions"].T
z = data["points"][:,2]
img = Image.new("RGB", (801,801), "#e8e7e5")
draw = ImageDraw.Draw(img)
for station,depth,h in sorted(zip(s,d,z),key=lambda row:row[2]):
    if abs(station)<8 and 0<depth<16 and 100<h<111:
        ix,iy=round((station+8)*50),round(depth*50)
        r=round((h-100)/11*255)
        draw.point((ix,iy),fill=(r,40,255-r))
for i in range(0,801,50):
    draw.line((i,0,i,800),fill=(135,140,135),width=1)
    draw.line((0,i,800,i),fill=(135,140,135),width=1)
    draw.text((i+3,5),str(i/50-8),fill="black")
    draw.text((3,i+5),str(i/50),fill="black")
img.save(here / "survey-depth-plan.png")
