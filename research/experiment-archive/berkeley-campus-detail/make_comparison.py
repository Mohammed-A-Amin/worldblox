from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
names=["South Hall","Wheeler","Campanile","Sather Gate"]
width,height=680,465
out=Image.new("RGB",(1408,2150),"#f3f2ed")
draw=ImageDraw.Draw(out)
def font(name,size):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/"+name+".ttf",size)
normal=font("Arial",18); bold=font("Arial Bold",25)
draw.text((16,10),"Berkeley campus",fill="#182d33",font=font("Arial Bold",38))
draw.text((16,57),"Matched offline views from the original and refined Roblox geometry",fill="#344b52",font=normal)
draw.text((16,97),"Original native build",fill="#182d33",font=bold)
draw.text((712,97),"Refined native build",fill="#182d33",font=bold)
for i,name in enumerate(names):
    y=132+i*500
    draw.text((16,y),name,fill="#182d33",font=normal)
    for x,stage in [(16,"before"),(712,"after")]:
        im=Image.open(root/f"views-{stage}"/f"{name}.png").convert("RGB")
        if im.size!=(width,height):raise ValueError(im.size)
        out.paste(im,(x,y+23))
out.save(root/"matched-campus-detail.jpg",quality=90)
