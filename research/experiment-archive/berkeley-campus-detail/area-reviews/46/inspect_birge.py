from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
from worldblox.grid import Grid
from worldblox.mapdata import load_map

root=Path("build/berkeley-campus-detail")
obs=Path("build/wall-observability")
manifest=json.loads((root/"ground-photo-final/Rebuilt/geometry/manifest.json").read_bytes())
grid=Grid(manifest["bounds_wsen"])
features,scenery,_=load_map(grid,Path(".cache/osm"),building_passages=True)
edges=json.loads((obs/"edges.json").read_bytes())["features"]
out=root/"area-reviews/46"
keys=[k for k,v in edges.items() if v["feature"]=="w24024501" and v["outward"][1] < -.9]
image=Image.new("RGB",(1500,780),"#f6f6f2")
paint=ImageDraw.Draw(image)
data={}
with np.load(obs/"primary_lidar.npz") as points:
 for j,key in enumerate(keys):
  info=edges[key]
  start=np.array(info["start"]); vector=np.array(info["axis"]); normal=np.array(info["outward"])
  s,d,y,c,f,l=points[key].T
  ground=y[c==2]
  gnd=float(np.median(ground))
  print("edge",key,len(s),"ground",gnd, "length",info["length_m"])
  for a in range(int(info["length_m"])):
   q=(s>a)&(s<a+1)&(d>-.7)&(d<.4)&(y>gnd+.8)&(y<gnd+4)&(f==l)
   if q.sum() >= 4:
     print(a,int(q.sum()),np.round(np.quantile(d[q],[.10,.5,.9]),2))
  paint.text((15+j*750,15),f"{key}  ground median {gnd:.2f} m NAVD88",fill="#19191b")
  for depth,rgb in [((-2,-.75),"#6e70b0"),((-.75,-.2),"#6548b0"),((-.2,.25),"#157970"),((.25,1.4),"#9b2105")]:
   valid=(s>0)&(s<info["length_m"])&(d>depth[0])&(d<depth[1])&(abs(y-gnd-3)<5)
   for a,b in zip(s[valid],y[valid],strict=True):
    xp=20+j*750+a*650/info["length_m"];yp=735-(b-gnd+2)*80
    paint.point((xp,yp),fill=rgb)
  for a in range(0,round(info["length_m"])+1,2):
   plot=20+j*750+a*650/info["length_m"]
   paint.text((plot,745),str(a),fill="#19191b")
  bridge_hits=[]
  for ident,poly,tags in features:
   if ident.startswith(("w24024500","w874446648","w24024501")) and ident != "w24024501":
    xy=np.asarray(poly.exterior.coords if poly.geom_type=="Polygon" else list(poly.geoms)[0].exterior.coords)
    station=(xy-start)@vector; off=(xy-start)@normal
    close=(off>-.4)&(off<5)&(station>-1)&(station<info["length_m"]+1)
    if close.any():
     bridge_hits.extend(dict(feature=ident, station_m=float(a),outset_m=float(b)) for a,b in zip(station[close],off[close]))
  print("bridge near edge:",bridge_hits)
  data[key]=dict(bridge_projection=bridge_hits,ground_m=gnd,local_points=len(s))
image.save(out/"north-wall-ground-returns.png")
(out/"north-wall-lookup.json").write_text(json.dumps(data,indent=2)+"\n")
