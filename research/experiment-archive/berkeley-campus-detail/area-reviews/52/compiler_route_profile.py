import json

import numpy as np
from PIL import Image,ImageDraw
from native import HERE, ORIGIN, local, assembled, decode, raw
from benchmark_native import once, read

build=HERE.parents[1]/"ground-photo-campus-v2"
place=once(build)
metadata=read(place.with_name("conversion.json"))
# Include every native support/collider from the approach tiles, with all
# chunks of each surface rather than only the last chunk with the same name.
origins={"r02_c05", "r03_c05"}
allowed={
    n["node"] for n in metadata["meshes"]
    if n["walkable"] and
    (n["node"]=="Collision-r03_c05_w24025424_0_0_0_building"
     or n["node"][:7] in origins and ("_ground" in n["node"] or any(m in n["node"] for m in (
        "_concrete_","_pavers_","_brick_","_asphalt_","_gravel_","_stairs_"))))
}
parts=decode(place,lambda n:n in allowed)
for node in list(parts):
    xyz=local(parts[node])
    keep=(xyz[:,:,0].max(axis=1)>-10)&(xyz[:,:,0].min(axis=1)<6)&(
        xyz[:,:,2].max(axis=1)>-14)&(xyz[:,:,2].min(axis=1)<17)
    parts[node]=raw(parts[node][keep])

def pathx(d):
    return np.interp(d,[-13.6,-12.92,-10.01,-6.49,-4.12,0,10.24,13.1,16.42],
                     [-4.81,-4.04,-.74,-.53,-.38,0,.64,.82,.67])
stations=np.arange(-13.5,17.,.25)
poses=np.c_[pathx(stations),np.full(len(stations),106.),stations]
start=assembled(poses)
results=[[] for _ in start]
for node,mesh in parts.items():
    if not len(mesh.faces):continue
    hits,ids,_=mesh.ray.intersects_location(start, np.tile([0,-1,0.],(len(start),1)),multiple_hits=True)
    for pt,i in zip(hits,ids,strict=True):
        y=pt[1]+ORIGIN[1]
        if y>89 and y<106: results[i].append([float(y),node])
clouds={}
for name in ('2021','2018'):
    archive=np.load(HERE/f"compiler-route-{name}.npz")["points"]
    xyz=local(archive[:,[0,2,1]]-ORIGIN)
    clouds[name]=xyz
    print(name,"all count",len(xyz))
for station in np.arange(-13,17):
    x=pathx(station)
    samples={}
    for name,pts in clouds.items():
        here=pts[(abs(pts[:,0]-x)<.8)&(abs(pts[:,2]-station)<.55)&(pts[:,1]>=93)&(pts[:,1]<105)]
        groups={}
        for interval in ((94,98),(98,100),(100,100.8),(100.8,101.45),(101.45,103.7)):
            vals=here[(here[:,1]>=interval[0])&(here[:,1]<interval[1]),1]
            if len(vals): groups[interval[0]]=(len(vals),round(float(np.median(vals)),3))
        samples[name]=groups
    idx=np.where(stations==station)[0][0]
    native=sorted(results[idx],reverse=True)[:5]
    print(station,round(float(x),2),samples,"native",[(round(y,3),name.replace("r03_c05_","")) for y,name in native])
canvas=Image.new("RGB",(1500,680),"#f7f5f0")
draw=ImageDraw.Draw(canvas)
pos=lambda d,y:(45+45*(d+14),632-50*(y-94))
for d in np.arange(-14,18):
    x=pos(d,94)[0]
    draw.line((x,30,x,632),fill="#c9c3b5")
    draw.text((x,639),str(d),fill="#222222")
for h in range(94,107):
    y=pos(0,h)[1]
    draw.line((45,y,1450,y),fill="#c9c3b5")
    draw.text((15,y-3),str(h),fill="#222222")
for name,marks in (("2021","#aa775c"),("2018","#417c78")):
    pts=clouds[name]
    near=pts[(abs(pts[:,0]-pathx(pts[:,2]))<.8)&(pts[:,2]>-14)&(pts[:,2]<17)&(pts[:,1]>93.8)&(pts[:,1]<106)]
    for _,y,d in near:
        px,py=pos(d,y)
        draw.ellipse((px-1,py-1,px+1,py+1),fill=marks)
for station,hits in zip(stations,results,strict=True):
    surfaces=[(y,name) for y,name in hits if not name.startswith("Collision-")]
    if not surfaces: continue
    height=max(y for y,name in surfaces)
    x,z=pos(station,height)
    draw.ellipse((x-2,z-2,x+2,z+2),fill="#1d2849")
draw.text((55,10),"Stephens north to south   orange=2021   green=2018   navy=packed walkable support   vertical datum NAVD88",fill="#222222")
canvas.save(HERE/"compiler-route-profile.png")
record={"path_station_depth_m":stations.tolist(),"packed_intersections":results}
(HERE/"compiler-route-profile.json").write_text(json.dumps(record,indent=2)+"\n")
