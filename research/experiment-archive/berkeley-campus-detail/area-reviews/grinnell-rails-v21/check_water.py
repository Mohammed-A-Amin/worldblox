"""Measure where the old rendered water proxy conflicts with the surveyed span."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely import Point
from benchmark_native import load_place,geometry_columns
from native_west_creek_deck import HERE,ORIGIN,PID,mapctx,mesh,mesh_heights,SCALE,FLIGHTS,lane_points,NODE

packed=load_place(HERE/"west-creek-deck-v21.rbxlx")
path=mapctx()[1][PID][0]
nodes={r["node"]:r for r in packed[0]["meshes"]}
def tri(name):
 r=nodes[name]
 return (geometry_columns(r,packed[2][r["key"]])[0].astype(float)+r["center"])*SCALE+ORIGIN
deck=tri(NODE)
water=tri("r02_c03_water_7")
deck_shape=shapely.union_all([p for p in shapely.polygons(deck[:,:,[0,2]]) if p.area>1e-8],grid_size=.00001)
woutline=shapely.union_all([p for p in shapely.polygons(water[:,:,[0,2]]) if p.area>1e-8])
cut=woutline.intersection(deck_shape)
print("water inside deck area",cut.area,cut.bounds)
s=np.linspace(0,path.length,120)
xy=lane_points(path,s,[-.80,-.6,-.3,0,.3,.6,.8]).reshape(-1,2)
wt=mesh_heights(mesh(water),xy)
top=mesh_heights(mesh(deck),xy)
for lane,(w,t) in enumerate(zip(wt.reshape(7,-1),top.reshape(7,-1),strict=True)):
 valid=np.isfinite(w)&np.isfinite(t)
 if valid.any():
  print(lane,"n",valid.sum(),"height",np.quantile(w[valid],[0,.5,1]),"residual",np.quantile((w-t)[valid],[0,.5,1]),"visible",int((w[valid]>t[valid]-.015).sum()))
for flight in FLIGHTS:
 cloud=np.load(HERE/f"{PID}-{flight}.npz")["cloud"]
 local=shapely.contains_xy(cut.buffer(2.6),cloud[:,0],cloud[:,1])
 c=cloud[local]
 print(flight, "class",np.unique(c[:,3],return_counts=True),"water class y",c[c[:,3]==9,2])
 select=c[(c[:,2]>72)&(c[:,2]<74.85)&(c[:,3]==2)]
 print("below deck near water",len(select),np.quantile(select[:,2],[.01,.10,.50,.90,.99]) if len(select) else [])
 print("Below lower border",np.round(select[::max(1,len(select)//15),:3],3))
