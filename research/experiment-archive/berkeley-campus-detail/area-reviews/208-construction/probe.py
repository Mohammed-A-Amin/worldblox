"""Read mapped connections, repeat LiDAR modes and packed intersections at the crossing."""
import json
from pathlib import Path

import numpy as np
import shapely
from benchmark_native import geometry_columns, load_place, once
from worldblox.grid import Grid
from worldblox.mapdata import load_map

here = Path(__file__).resolve().parent
base = here.parents[1] / 'ground-photo-campus-v20-verified'
manifest = json.loads((base/'Rebuilt/geometry/manifest.json').read_text())
origin = np.array(manifest['assembled_origin_east_up_south_m'])
frame = json.loads((here/'frame.json').read_text())
center, axis, across = (np.asarray(frame[k]) for k in ('center', 'axis', 'across'))
grid = Grid(manifest['bounds_wsen'])
raw, scene, _ = load_map(grid, Path('.cache/osm'))
owner = next(f for f in scene.features if f.id == frame['feature'])
near = [f for f in scene.features if f.centerline is not None and f.centerline.distance(owner.centerline)<5]
print('map', [(f.id, f.kind, f.tags, list(shapely.get_coordinates(f.centerline))) for f in near])
print('lonlat', grid.lonlat(*center))
stations = np.arange(-8.5, 9, .5)
offsets = [-.65, 0, .65]
probe = np.array([(s,d) for s in stations for d in offsets])
def cross2d(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


levels = {}
payload, _, blobs, _, runtime = load_place(once(base))
scale = payload['metersPerStud']
for row in payload['meshes']:
    xyz = np.frombuffer(blobs[row['key']], '<f4', count=row['counts'][0]*3).reshape(-1,3)*scale + (np.array(row['center'])*scale+origin)
    horizontal = xyz[:,[0,2]]-center
    if not ((horizontal.min(axis=0)<12)&(horizontal.max(axis=0)>-12)).all():
        continue
    packed = (geometry_columns(row, blobs[row['key']])[0]+row['center'])*scale + origin
    delta = packed[:,:,[0,2]]-center
    xy = np.stack((delta@axis,delta@across),axis=-1)
    mask = ((xy.min(axis=1)<[9,1])&(xy.max(axis=1)>[-9,-1])).all(axis=1)
    xy, packed = xy[mask], packed[mask]
    if len(xy)==0:
        continue
    a,b,c = xy.transpose(1,0,2)
    with np.errstate(divide='ignore',invalid='ignore'):
        q = probe[:,None,:]-a
        u = cross2d(q,c-a)/cross2d(b-a,c-a)
        v = cross2d(b-a,q)/cross2d(b-a,c-a)
        good = (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
        heights = (1-u-v)*packed[:,0,1]+u*packed[:,1,1]+v*packed[:,2,1]
    hits = [[round(float(n),3) for n in sorted(set(np.round(h[g],3)))] for h,g in zip(heights,good)]
    if any(hits):
        name=row['node']
        levels[name] = dict(key=row['key'], walkable=row.get('walkable'), collision_proxy=row.get('collisionProxy'), maps=row.get('maps'), hits=hits)
        print(name, row['key'], row.get('walkable'), row.get('collisionProxy'), [(float(s),hits[i*3+1]) for i,s in enumerate(stations) if hits[i*3+1]])
stats={}
for file in sorted(here.glob('*.npy')):
    cloud=np.load(file)
    sections=[]
    for station in stations:
        z=np.sort(cloud[(abs(cloud[:,0]-station)<=.34)&(abs(cloud[:,1])<=.90),2])
        bands=np.split(z,np.flatnonzero(np.diff(z)>.15)+1)
        sections.append([(len(band),round(float(np.median(band)),3)) for band in bands if len(band)])
    stats[file.stem]=dict(crop_count=len(cloud),sections=sections)
    print(file.stem,len(cloud),list(zip(stations.tolist(),sections)))
(here/'evidence.json').write_text(json.dumps(dict(stations=stations.tolist(), offsets=offsets, packed=levels, lidar=stats),indent=2)+'\n')

span = frame['length_m']/2
sample = np.array([(s,d) for edge in (-span, span)
                   for s in edge+np.array([-.20,-.05,-.005,.005,.05,.20])
                   for d in offsets])
print('creek intersection', next(f.centerline for f in near if f.id=='w25017127').intersection(owner.centerline))
print('packed crossing node bounds and collision policy')
for row in payload['meshes']:
    if row['key'] not in ('mesh_01847','mesh_01853','mesh_01922'):
        continue
    tri = (geometry_columns(row, blobs[row['key']])[0]+row['center'])*scale+origin
    dh = tri[:,:,[0,2]]-center
    coords = np.stack((dh@axis,dh@across),axis=-1)
    a,b,c = coords.transpose(1,0,2)
    with np.errstate(divide='ignore',invalid='ignore'):
        q = sample[:,None,:]-a
        u = cross2d(q,c-a)/cross2d(b-a,c-a)
        v = cross2d(b-a,q)/cross2d(b-a,c-a)
        good = (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
        heights = (1-u-v)*tri[:,0,1]+u*tri[:,1,1]+v*tri[:,2,1]
    print(row, 'xyz extent',tri.min(axis=(0,1)).tolist(),tri.max(axis=(0,1)).tolist(),
          'station/lateral extent',coords.min(axis=(0,1)).tolist(),coords.max(axis=(0,1)).tolist())
    print([(pt.tolist(),round(float(max(h[g])),4)) for pt,h,g in zip(sample,heights,good) if g.any()])
for file in sorted(here.glob('*.npy')):
    cloud = np.load(file)
    sel = cloud[(abs(cloud[:,0])<=span)&(abs(cloud[:,1])<=.85)&(cloud[:,2]>=78)&(cloud[:,2]<=80)]
    print('returns between 78 and 80 within nominal deck',file.stem,len(sel),np.round(sel,3).tolist())

build = runtime['build']
assert b'info.walkable == true' in build
print('embedded Build module uses walkable to gate CanCollide')
row = next(row for row in payload['meshes'] if row['key']=='mesh_01922')
bridge = (geometry_columns(row,blobs[row['key']])[0]+row['center'])*scale+origin
d = bridge[:,:,[0,2]]-center
s, t = d@axis, d@across
local = (abs(s)<=span+1e-4).all(axis=1)&(abs(t)<=.85+1e-4).all(axis=1)
print('scoped deck face count and limits', int(local.sum()), bridge[local].min(axis=(0,1)).tolist(), bridge[local].max(axis=(0,1)).tolist(), 'other wood faces',int((~local).sum()))
assert local.sum() == 28
