from pathlib import Path
import numpy as np
import trimesh
from benchmark_native import geometry_columns, load_place, once, read
from native_mccone_canopy import replay_mccone_canopy, HOST
from worldblox.experiment import mesh_heights
from worldblox.export import write_json

root=Path("build/berkeley-campus-detail")
base=root/"ground-photo-campus-v2"
directory=root/"area-reviews/53"
m=read(base/"Rebuilt/geometry/manifest.json")
meta,_,blobs,_,_=load_place(once(base))
scene=trimesh.Scene()
floors=[]
for info in meta["meshes"]:
    node=info["node"]
    host=node=="Collision-"+HOST
    fields=node.split("_")
    floor=node[:7] in {"r00_c03","r00_c04","r00_c05","r01_c03","r01_c04","r01_c05"} and (
        len(fields)>2 and fields[2] in {"ground","concrete","pavers","asphalt","gravel","brick","path"})
    if not (host or floor):
        continue
    xyz=(geometry_columns(info,blobs[info["key"]])[0].astype(float)+info["center"])*.28
    mesh=trimesh.Trimesh(vertices=xyz.reshape(-1,3),faces=np.arange(xyz.size//3).reshape(-1,3),process=False)
    if host:
        scene.add_geometry(mesh,node_name=HOST,geom_name=HOST)
    elif floor:
        floors.append(mesh)
        scene.add_geometry(mesh, node_name=node+"_"+info["key"], geom_name=node+"_"+info["key"])
receipt=replay_mccone_canopy(scene,m,directory)
meta=read(directory/"review.json")
origin=np.array(m["assembled_origin_east_up_south_m"])
frame=meta["frame"]
fit=meta["observed"]["primary_fit"]
stations=np.linspace(fit["slab_start_m"]+.1,fit["slab_end_m"]-.1,130)
depth=np.linspace(.03,fit["slab_front_depth_from_mapped_wall_m"]-.01,9)
s,d=np.meshgrid(stations,depth)
xy=np.array(frame["station_zero_east_south_m"])-origin[[0,2]]+s.ravel()[:,None]*frame["axis_east_south"]+d.ravel()[:,None]*frame["outward_east_south"]
ground=mesh_heights(trimesh.util.concatenate(floors),xy)
height=fit["slab_top_elevation_m"]-.23-origin[1]-ground
valid=np.isfinite(height)
print("Covered underside samples",int(valid.sum()),"of",len(valid),"floor chunks",len(floors),flush=True)
assert valid.sum()>=100
receipt["apron_probe"]=dict(matches=int(valid.sum()),min_clearance_m=float(height[valid].min()),
                            under_2_2m=int((height[valid]<2.2).sum()))
if receipt["apron_probe"]["under_2_2m"]:
    raise ValueError(f"McCone canopy conflicts with existing walkable paving: {receipt['apron_probe']}")
write_json(directory/"adapter-grade.json",receipt)
print(receipt["apron_probe"])
