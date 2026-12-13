from pathlib import Path
import base64
from collections import defaultdict
import numpy as np
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from native_starr_screen import EDGE, HOST, STATIONS, UPPER, LOWER
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame
from worldblox.export import write_json

area=Path(__file__).resolve().parent; out=area/'native-verification'
original=area.parents[2]/'ground-photo-campus-v11-verified';source=once(original); place=next(out.glob('*.rbxlx'))
receipt=read(out/'starr-screen-receipt.json'); assert checksum(place)==receipt['place_sha256'] and checksum(source)==receipt['input_place_sha256']
original_proxy=[]
for path in [source,place]:
    m=read(path.with_name('conversion.json')); collisions=[item for item in m['meshes'] if item['node']=='Collision-'+HOST]; proxy,=collisions
    keep={proxy['key']:proxy}
    if path==place:
        keep.update({item['key']:item for item in m['meshes'] if '_starr_south_screen_' in item['node'] or item['node']==HOST+'-wall-finish'})
    cache=defaultdict(dict)
    for (_,key,chunk),value in streamed_values(path,{'Geometry'},keys=keep): cache[key][chunk]=value
    blobs={key:base64.b64decode(''.join(chunks[c] for c in sorted(chunks)),validate=True) for key,chunks in cache.items()}
    original_proxy.append(blobs[proxy['key']])
assert original_proxy[0]==original_proxy[1]
scale=m['metersPerStud']; parts=[]
for key,entry in keep.items():
    if entry.get('collisionProxy'): continue
    xyz=(geometry_columns(entry,blobs[key])[0].astype(float)+entry['center'])*scale
    parts.append(xyz)
positions=np.concatenate(parts).reshape(-1,3)
mesh=trimesh.Trimesh(positions,np.arange(len(positions)).reshape(-1,3),process=False)
origin=np.asarray(read_manifest(original)['assembled_origin_east_up_south_m']); edge=read(Path('build/wall-observability/edges.json'))['features'][EDGE]
start=np.asarray(edge['start'])-origin[[0,2]]; frame=WallFrame.from_edge(start,start+np.asarray(edge['axis'])*edge['length_m'])
samples=np.array([[s,y-origin[1]] for s in np.linspace(STATIONS[0]+.55,STATIONS[1]-.55,15) for y in np.linspace(LOWER+.55,UPPER-.55,8)])
eye=frame.position(samples,2.0); headings=np.tile([-frame.outward[0],0.,-frame.outward[1]],(len(eye),1)); hits,which,_=mesh.ray.intersects_location(eye,headings,multiple_hits=False)
assert len(which)==len(eye); depth=frame.project(hits)[:,2];assert np.all((-1.6<depth)&(depth<-.5))
receipt['packed_south_screen_visibility']={'sample_count':len(depth),'first_visible_depth_range_m':[float(depth.min()),float(depth.max())], 'original_collision_blob_retained':True}
write_json(out/'starr-screen-receipt.json',receipt)
print(receipt['packed_south_screen_visibility'])
