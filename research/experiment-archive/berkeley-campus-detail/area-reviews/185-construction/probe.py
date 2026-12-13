from pathlib import Path
import sys, json
import numpy as np
from pyproj import Transformer
d=Path(__file__).parent
sys.path.insert(0,str(d.parent/'103-construction'))
from native_north_gate_hall import load, blob, positions
root=d.parents[1]/'ground-photo-campus-v19-verified'
base=root/'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
osm=json.loads((d/'osm-24025048.json').read_text())['elements']
p={n['id']:(float(n['lon']),float(n['lat'])) for n in osm[:-1]}
t=Transformer.from_crs(4326,32610,always_xy=True)
origin=np.array(t.transform(*p[12646825320])) - np.array([-129.91895068,357.34534764])
def xy(i):
    return (np.array(t.transform(*p[i]))-origin)*[1,-1]
nodes=osm[-1]['nodes']
for a,b in zip(nodes,nodes[1:]):
    print(a,b,xy(a).round(3), np.linalg.norm(xy(b)-xy(a)).round(2))
_,payload,_,meta,arrays=load(base)
for mesh in meta['meshes']:
    name=mesh['node']
    if 'w24025048' not in name and not (name.startswith('r00_c04') and ('concrete' in name or 'stairs' in name)):
        continue
    xyz=positions(mesh,blob(arrays[mesh['key']]))
    center=xy(319634318)
    points=xyz[np.all(np.abs(xyz[:,:,[0,2]].mean(axis=1)-center)<[4,7],axis=1)]
    if len(points): print(name,len(points),points.min(axis=(0,1)).round(2),points.max(axis=(0,1)).round(2),np.unique(points[:,:,1].round(2))[:45])
