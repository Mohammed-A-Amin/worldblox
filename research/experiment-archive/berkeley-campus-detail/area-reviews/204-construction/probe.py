import json
from pathlib import Path
import numpy as np
from shapely import Point
from screen import path_catalog, FLIGHTS, MAP
from benchmark_native import geometry_columns, load_place, once
from grade_native_crossings import local_meshes
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights
HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
BASE=DETAIL/'ground-photo-campus-v20-verified'
ORIGIN=np.array(json.loads((BASE/'Rebuilt/geometry/manifest.json').read_text())['assembled_origin_east_up_south_m'])
PID=109187414
grid=Grid()
line=path_catalog(grid)[PID]
start,end=np.array(line.coords)
ax=(end-start)/line.length
lat=np.array([-ax[1],ax[0]])
middle=(start+end)/2

def xy(s,l):
    return start+np.asarray(s)[...,None]*ax+np.asarray(l)[...,None]*lat

def main():
    els=json.loads(MAP.read_bytes())['elements']
    way=next(e for e in els if e['type']=='way' and e['id']==PID)
    print('OSM',way)
    nodes={e['id']:(e['lon'],e['lat']) for e in els if e['type']=='node'}
    for w in els:
        if w['type']=='way' and set(w['nodes'])&set(way['nodes']):
            print(w['id'],w.get('tags'),[(nodes[n],(np.array(grid.project(*nodes[n]))-start)@np.array([ax,lat]).T) for n in w['nodes']][:18])
    for flight in FLIGHTS:
        cloud=np.load(HERE.parent/'west-creek-bridge-v18'/f'{PID}-{flight}.npz')['cloud']
        s,l=((cloud[:,:2]-start)@np.array([ax,lat]).T).T
        z=cloud[:,2]
        print(flight)
        for station in np.arange(-4,13,.5):
            near=abs(s-station)<.28
            levels=[]
            for a,b in [(-2,-1.25),(-1.25,-.5),(-.5,.5),(.5,1.25),(1.25,2)]:
                zz=np.sort(z[near&(l>a)&(l<b)&(z>80)&(z<88)])
                groups=np.split(zz,np.flatnonzero(np.diff(zz)>.13)+1)
                levels.append([(len(g),round(np.median(g),2)) for g in groups if len(g)])
            print(station,levels)
    loaded=load_place(once(BASE))
    local=local_meshes(BASE,middle,14,packed=loaded)
    s=np.arange(-5,14,.25)
    q=xy(s,0)
    floors={k:mesh_heights(v,q) for k,v in local.items() if v}
    for i,a in enumerate(s):
        print('F',a, {k:round(v[i],3) for k,v in floors.items()})
    tiles=tuple(t.key+'_' for t in grid.tiles() if t.polygon.intersects(Point(middle).buffer(25)))
    for row in loaded[0]['meshes']:
        name=row['node']
        if not name.removeprefix('Collision-').startswith(tiles):
            continue
        tri=(geometry_columns(row,loaded[2][row['key']])[0].astype(float)+row['center'])*.28+ORIGIN
        sl=(tri[:,:,[0,2]]-start)@np.array([ax,lat]).T
        sel=((sl.min(axis=1)<[11,2])&(sl.max(axis=1)>[-2,-2])).all(axis=1)
        if sel.any():
            print('M',name,row['key'],row.get('walkable'),row.get('collisionProxy'),int(sel.sum()),np.round(tri[sel].min(axis=(0,1)),3),np.round(tri[sel].max(axis=(0,1)),3), 'near',int((sel&(tri[:,:,1].min(axis=1)<86)&(tri[:,:,1].max(axis=1)>81)).sum()))
if __name__=='__main__':
    main()
