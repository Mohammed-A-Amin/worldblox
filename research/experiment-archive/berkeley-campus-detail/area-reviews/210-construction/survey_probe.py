from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

out = Path(__file__).parent
source = out.parent / '152/mitchell-monument'
center = np.array([795.209961, 327.092283])
for name in ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
    points = np.load(source / (name + '.npy'))
    print(name, points.shape, points.min(axis=0), points.max(axis=0))
    xy = points[:, :2] - center
    bounds = 10
    scale = 40
    img = Image.new('RGB', (800, 800), '#171717')
    draw = ImageDraw.Draw(img)
    for i in range(-10,10):
        c = (i+10)*scale
        draw.line((c,0,c,800),fill='#373737')
        draw.line((0,c,800,c),fill='#373737')
    subset = (abs(xy) < bounds).all(axis=1)
    for (x,y),z in zip((xy[subset]+bounds)*scale,points[subset,2]):
        color = '#4f4f4f' if z < 98.52 else '#75eaff' if z < 98.88 else '#ff9f70' if z < 99.57 else '#4c8d48' if z < 101 else '#544481'
        draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
    draw.ellipse((394,394,406,406),outline='white')
    img.save(out / (name + '-plan.png'))
