from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from host import OUT

A = np.array([579.875,716.655])
B = np.array([572.924,672.890])
L = float(np.linalg.norm(B-A))
U = (B-A)/L
N = np.array([-U[1],U[0]])

def survey():
    for year in (2021,2018):
        q = np.load(OUT/f"survey-{year}.npz")["points"]
        s = (q[:,:2]-A)@U
        d = (q[:,:2]-A)@N
        y = q[:,2]
        image = Image.new("RGB",(1150,640),"white")
        draw = ImageDraw.Draw(image)
        for i in range(2):
            def px(s, v):
                return (25+(s+3)*23, 35+i*302+(_top-v)*_scale)
            _top,_scale = (5.,22) if i==0 else (92.,16)
            v = (d,y)[i]
            mask = (s>-3)&(s<46)&(d>-7)&(d<5)&(y>74)&(y<92)
            cols=np.where(y<79,"#5284b4",np.where(y<85,"#cf6a2b","#222222"))
            for a,b,col in zip(s[mask],v[mask],cols[mask]):
                draw.point(px(a,b),fill=col)
            for a in range(0,45,5):
                draw.line([px(a,_top),px(a,_top-13)],fill="#bbbbbb")
                draw.text(px(a,_top),str(a),fill="black")
            lines=range(-6,6,1) if i==0 else range(76,93,2)
            for b in lines:
                draw.text(px(-2,b),str(b),fill="black")
                if b==0 or i==1:
                    draw.line([px(0,b),px(44,b)],fill="#cccccc")
        image.save(OUT/f"survey-screen-{year}.png")

if __name__ == "__main__":
    survey()
