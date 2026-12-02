"""Test proposed apertures against hand-labelled air and masonry pixels in registered views."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import trimesh

sys.path.insert(0,str(Path("research/berkeley/campanile-views").resolve()))
from register import cameras, HERE, OUT
from grade import footprint, ground_z
from worldblox.export import write_json

views,_=cameras()
reg=json.loads((HERE/"fit.json").read_text())
rotation=np.array(reg["rotation_row_major"])
scale=reg["scale_m_per_local_unit"]
shift=np.array(reg["translation_m"])
poly,_=footprint()
ground,_=ground_z(poly)
center=np.r_[poly.centroid.x,poly.centroid.y,ground+64]
out=Path("build/belfry-validation")
frames=(10,100,190,280)
def crop_info(frame):
    cam=views[frame]
    v=cam@np.r_[((center-shift)@rotation.T)/scale,1]
    x,y=np.round(v[:2]/v[2]).astype(int)
    return x-170,y-150

if __name__=="__main__" and "--crops" in sys.argv:
    for frame in frames:
        left,top=crop_info(frame)
        im=Image.open(OUT/f"{frame:04d}.jpeg").crop((left,top,left+340,top+300))
        im.save(out/f"view-{frame}.jpg")
    quit()

# Pixel coordinates in the fixed crops. Opening labels lie behind the arch lip
# (including protective grilles). Solid controls lie on adjacent piers or spandrels.
labels={
 100: {"opening":[(54,228),(123,245),(62,268),(133,279)],"solid":[(28,257),(96,265),(176,251),(80,188)]},
 190: {"opening":[(89,195),(151,212),(213,232),(155,257)],"solid":[(49,215),(125,235),(185,263),(255,252)]},
 280: {"opening":[(32,232),(106,247),(240,235),(270,204)],"solid":[(69,255),(162,249),(215,259),(119,200)]}
}
def tower(folder):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    datum=np.array(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load(folder/"campus.glb",process=False)
    parts=[]
    for n in scene.graph.nodes_geometry:
        if "_w1013163515_" in n or "_w24024507." in n:
            mat,key=scene.graph[n]
            m=scene.geometry[key].copy()
            m.apply_transform(mat)
            m.apply_translation(datum)
            parts.append(m)
    mesh=trimesh.util.concatenate(parts)
    local_ground=mesh.bounds[0,1]+.15
    return mesh,local_ground

rows=[]
base,base_ground=tower(Path("build/berkeley-clock-tower-shared"))
candidate,_=tower(Path("build/berkeley-clock-belfry"))
for frame,classes in labels.items():
    P=views[frame]
    camera_local=-np.linalg.solve(P[:,:3],P[:,3])
    cam=scale*(camera_local@rotation)+shift
    start=np.array([cam[0],cam[2]-ground+base_ground,-cam[1]])
    crop=np.array(crop_info(frame))
    for cls, pixels in classes.items():
        for px in pixels:
            direction=np.linalg.solve(P[:,:3],np.r_[crop+px,1])@rotation
            direction=direction[[0,2,1]]*[1,1,-1]
            direction/=np.linalg.norm(direction)
            distances=[]
            for mesh in (base,candidate):
                hit,_,_=mesh.ray.intersects_location(start[None],direction[None],multiple_hits=False)
                distances.append(float(np.linalg.norm(hit[0]-start)) if len(hit) else None)
            decision=None if distances[0] is None else (distances[1] is None or distances[1]-distances[0]>.60)
            rows.append(dict(frame=frame,pixel=px,label=cls,opened=decision,distances_m=distances))
write_json(Path(__file__).with_name("arch-pixels.json"),rows)
for cls in ("opening","solid"):
    print(cls,[sum(r["label"]==cls and r["opened"] is val for r in rows) for val in (True,False,None)])
