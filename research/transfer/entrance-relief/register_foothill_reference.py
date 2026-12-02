"""Register the campus slope-map detail with visible footprint corners; keep registration uncertainty explicit."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

here=Path('research/transfer/entrance-relief')
root=Path('build/foothill-platform-data')
# Corresponding north frontage and west wall corners on the archival base map.
world=np.array([[936,-4.2],[938.3,-7.5],[952.7,-10.1],[958.5,-7.4],[968.6,-9.5],
                [968.3,-11.7],[973.6,-12.7],[974.1,-11.4],[996.2,-15.6],[942.6,23.1]])
pixel=np.array([[172,386],[183,370],[306,353],[328,370],[411,357],
                [408,337],[447,332],[449,341],[612,317],[216,582]])
def fit(x,y):
    x0=x.mean(axis=0);y0=y.mean(axis=0)
    a=x-x0;b=y-y0
    u,s,v=np.linalg.svd(a.T@b);R=u@v
    mat=R*s.sum()/(a*a).sum()
    return mat,y0-x0@mat

mat,offset=fit(world,pixel)
scale=np.sqrt(np.linalg.det(mat))
loo=[]
for j in range(len(world)):
    k=np.arange(len(world))!=j;t,o=fit(world[k],pixel[k]);loo.append(float(np.linalg.norm(world[j]@t+o-pixel[j])/scale))
sites=json.loads((here/'foothill-path-ground.json').read_bytes())[0]['sites']
img=Image.open(root/'foothill-slopes-detail.png').convert('RGB');draw=ImageDraw.Draw(img)
xy=np.array([s['xy'] for s in sites]);p=xy@mat+offset
draw.line([tuple(q) for q in p],width=3,fill='#ed5b18')
for i in range(0,len(sites),8):
    draw.text(tuple(p[i]+[1,3]),str(int(sites[i]['distance_m'])),fill='#8a2200',stroke_width=1,stroke_fill='white')
for q in pixel:draw.ellipse([tuple(q-2),tuple(q+2)],fill='blue')
img.save(root/'slope-map-registered.jpg')
print(json.dumps(dict(scale_px_per_m=scale,leave_one_corner_out_errors_m=loo,median_m=float(np.median(loo))),indent=2))
