from pathlib import Path
import sys,json
import numpy as np
from collections import Counter
sys.path.insert(0,"research/berkeley/accuracy-pilot")
from audit_native_walls import native_walls, read_manifest
from benchmark_native import once
from worldblox.architectural_facade import WallFrame
f="w24024508"
key=f+"-e0001"
b=Path("build/berkeley-campus-detail/refined")
obs=Path("build/wall-observability")
e=json.loads((obs/"edges.json").read_bytes())["features"][key]
a=np.asarray(e["start"]); end=a+e["length_m"]*np.asarray(e["axis"])
frame=WallFrame.from_edge(a,end)
origin=np.asarray(read_manifest(b)["assembled_origin_east_up_south_m"])
for label in ("primary_lidar","evaluation_only_lidar"):
 with np.load(obs/(label+".npz")) as z:
  s,d,y,c,first,last=z[key].T
 surf=(c==2) | (c==6) | ((c==1)&(first==1)&(last==1))
 print(label,Counter(c.tolist()))
 for window in [(0,4),(12,17),(24,29),(37,41),(50,55)]:
  mask=(s>window[0]) & (s<window[1]) & surf
  for lower,upper in [(-2,-.75),(-.75,-.2),(-.2,.2),(.2,.6),(.6,2)]:
   h=mask & (d>lower)&(d<upper)
   if h.any(): print(window,(lower,upper),h.sum(),Counter(np.round(y[h]*2)/2).most_common(10))
 for vals,edges in [(y,np.arange(87,118,.25))]:
  hist,edges=np.histogram(vals[surf&(s>1)&(s<53)&(abs(d)<.2)],edges)
  print([(h,n) for h,n in zip(edges,hist) if n>=5])
wall,_=native_walls(once(b),{f},origin,.28,include_modules=False,include_roofs=True)
mesh=wall[f]
loc=frame.project(mesh.triangles.reshape(-1,3)).reshape(-1,3,3)
planar=abs(loc[:,:,2]).max(1)<.15
print("planar",planar.sum(),np.unique(np.round(loc[planar,:,1],2)))
np.savez_compressed("build/berkeley-campus-detail/ground-facade-pilot/bancroft-plane.npz",corners=loc)
