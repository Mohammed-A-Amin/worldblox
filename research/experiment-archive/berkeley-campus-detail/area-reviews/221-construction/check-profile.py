"""Compare surveyed overpass profile to packed V21 floor triangles."""
import base64
import json
from pathlib import Path
import re

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping

HERE = Path(__file__).resolve().parent
controls = json.loads((HERE / "controls.json").read_text())
origin = np.array(controls["origin_east_up_south_m"])
entrance = np.array(controls["west_entrance_east_south_m"])
frame = np.array(controls["axis_and_outward_east_south"])
baseline = next((HERE.parents[1] / 'ground-photo-campus-v21-verified').glob('Roblox Studio/Campus/*.rbxlx'))
depths = np.arange(7.0, 12.01, .25)
for name in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
    cloud = np.load(HERE / f"{name}.npz")
    s, d = cloud["positions"].T
    z = cloud["points"][:,2]
    print(name)
    for a,b in zip(depths[:-1],depths[1:]):
        mask = (abs(s+.75)<.75) & (d>=a) & (d<b)
        levels = z[mask]
        print(a, [(len(v), v.round(3).tolist() if len(v)<12 else np.quantile(v,[0,.5,1]).round(3).tolist()) for v in (levels[levels<103],levels[(levels>=103)&(levels<=105.3)],levels[levels>105.3])])
with open_mapping(baseline) as file:
    native = field(file,'manifest')[2]
    selected = [item for item in native["meshes"] if item.get("walkable") and item["node"].startswith("r00_c05")]
    heights = np.full((3,len(depths)),np.nan)
    for item in selected:
        packet = b''.join(re.findall(rb'<string name="Value">([^<]+)',group_bytes(file,'Geometry',item['key'])))
        packed = geometry_columns(item, base64.b64decode(packet,validate=True))[0]
        points=(packed.astype(float)+item["center"])*native["metersPerStud"]+origin
        plan=(points[..., [0,2]]-entrance)@frame.T
        if plan[:,:,0].min()>1 or plan[:,:,0].max()<-2 or plan[:,:,1].min()>12 or plan[:,:,1].max()<7:
            continue
        for i,station in enumerate([-1.75,-.75,.25]):
            for j,depth in enumerate(depths):
                point = np.array([station,depth])
                for tri, xyz in zip(plan,points):
                    if not np.all((tri.min(0)<=point)&(point<=tri.max(0))):
                        continue
                    m=(tri[1:]-tri[0]).T
                    if abs(np.linalg.det(m))<1e-12:
                        continue
                    u,v = np.linalg.solve(m,point-tri[0])
                    if min(u,v)>=-1e-8 and u+v<=1+1e-8:
                        heights[i,j]=np.fmax(heights[i,j], np.array([1-u-v,u,v])@xyz[:,1])
print("native depth profiles", depths.tolist())
print(heights.round(3))
(HERE / "native-profile.json").write_text(json.dumps({"depths_m":depths.tolist(),"stations_m":[-1.75,-.75,.25],"highest_walkable_navd88_m":heights.tolist()},indent=2)+"\n")
