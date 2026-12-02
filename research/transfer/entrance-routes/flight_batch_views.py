"""Select the median applied ID per direction before scoring either mesh."""
import json
import sys
from pathlib import Path
import numpy as np
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces
folder=Path(sys.argv[1]);meta=json.loads((folder/'manifest.json').read_bytes())
g=Grid(meta['bounds_wsen']);_,sc,_=mapdata.load_map(g,Path('.cache/osm'))
fits=json.loads((folder/'flight-profiles.json').read_bytes())
views=[]
for sign in [-1,1]:
    flights=sorted([f for f in sc.features if f.id in fits and f.kind=='steps' and f.id!='w407995244' and sign*fits[f.id]['rise_m']>0],key=lambda f:f.id)
    if not flights:continue
    f=flights[len(flights)//2];line=f.centerline
    p=fits[f.id];start=p['first_drop_m'];last=start+(mapdata._stair_count(f)-1)*p['tread_run_m']
    target=np.array(line.interpolate((start+last)/2).coords[0])
    low=0 if sign>0 else -1
    end=np.array(line.coords[low]);out=end-np.array(line.coords[1 if sign>0 else -2]);out/=np.linalg.norm(out)
    eye=end+out*3+out[::-1]*[-1,1]*.4
    t=next(t for t in g.tiles() if t.bounds[0]<=eye[0]<=t.bounds[2] and t.bounds[1]<=eye[1]<=t.bounds[3])
    y=TerrainFaces(t.bounds,np.load(folder/'terrain'/(t.key+'.npy'))).height(eye[None,:])[0]+1.65
    h=p['upper_landing_height_m']+p['rise_m']*mapdata._stair_count(f)/2
    origin=meta['assembled_origin_east_up_south_m']
    views.append(dict(name=f.id,eye=([eye[0],y,eye[1]]-np.array(origin)).tolist(),target=([target[0],h,target[1]]-np.array(origin)).tolist()))
(folder/'cameras.json').write_text(json.dumps(views,indent=2)+'\n')
