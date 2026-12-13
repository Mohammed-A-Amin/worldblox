"""Inspect the exact native fountain and independent airborne returns."""
from collections import Counter
from pathlib import Path
import json
import sys
import laspy
import numpy as np
from scipy.optimize import least_squares
from shapely import Point, Polygon
import trimesh

from audit_native_walls import read_manifest
from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, geometry_columns, once
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights
from worldblox.survey import _intersects, _mercator, GEODETIC_RADIUS, PRIMARY, REFERENCE

area=Path(__file__).resolve().parent
src=Path(sys.argv[1]); native=once(src); manifest=read_manifest(src); origin=np.array(manifest['assembled_origin_east_up_south_m'])
grid=Grid(manifest['bounds_wsen']); raw=Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
osm={(r['type'],r['id']):r for r in json.loads(raw.read_bytes())['elements']}
feature=osm['node',2192297015]; center=np.array(grid.project(feature['lon'],feature['lat']))
rings={}
for way in (188434148,208978821):
    ll=[(osm['node',node]['lon'],osm['node',node]['lat']) for node in osm['way',way]['nodes']]
    ring=np.array(grid.project(*np.transpose(ll))).T
    sol=least_squares(lambda p: np.linalg.norm(ring[:-1]-p[:2],axis=1)-p[2],np.r_[center,3])
    rings[way]=ring.tolist()
    print(way,sol.x, 'ring deviation', max(abs(sol.fun)), 'map center drift',np.linalg.norm(center-sol.x[:2]))
    if way==208978821: center,rad=sol.x[:2],sol.x[2]
tile,=(p for p in grid.tiles() if p.polygon.covers(Point(center)))
assert tile.polygon.contains(Point(center).buffer(8))
meta,_,blobs,_,_=load_place(native); index=furniture_free_geometry(meta)
for kind,parts in index[tile.key].items():
    pts=center+[[-5,0],[-4,0],[-3.3,0],[-3,0],[0,0],[3,0],[3.3,0],[4,0],[5,0],[0,-4],[0,4]]
    rows=mesh_heights(tile_surfaces(parts,blobs,origin,meta['metersPerStud']),pts)
    print(tile.key,kind,np.round(rows,4))
print('local native surfaces and face counts')
for item in meta['meshes']:
    if not item['node'].startswith(tile.key+'_'):continue
    pc=(geometry_columns(item,blobs[item['key']])[0].astype(float)+item['center'])*meta['metersPerStud']+origin
    bounding=np.stack((pc.min(axis=1),pc.max(axis=1)))
    sel=np.flatnonzero(np.all((bounding[0][:,[0,2]] < center+4)&(bounding[1][:,[0,2]] > center-4),axis=1))
    if not len(sel): continue
    part=pc[sel]
    print(item['node'],len(sel),np.round([part.min(axis=(0,1)),part.max(axis=(0,1))],3).tolist(),item.get('walkable'))
ll=grid.lonlat([center[0]-12,center[0]+12],[center[1]+12,center[1]-12])
x,y=_mercator(*ll)
bounds=(x[0],y[0],x[1],y[1])
for dataset in (PRIMARY,REFERENCE):
    cache=Path('.cache/worldblox/survey/raw')/dataset; cube=json.loads((cache/'ept.json').read_text())['bounds']
    hits=[]
    for p in sorted((cache/'ept-data').glob('*.laz')):
        if not _intersects(p.stem,bounds,cube):continue
        cloud=laspy.read(p); xy=np.array([np.asarray(cloud.x),np.asarray(cloud.y)])
        mask=((xy.T>np.array(bounds[:2]))&(xy.T<np.array(bounds[2:]))).all(axis=1)&~np.asarray(cloud.withheld,dtype=bool)
        if not mask.any():continue
        lon=np.degrees(xy[0][mask]/GEODETIC_RADIUS);lat=np.degrees(np.arctan(np.sinh(xy[1][mask]/GEODETIC_RADIUS)))
        east,south=grid.project(lon,lat)
        hits.append(np.c_[east,south,np.asarray(cloud.z)[mask],np.asarray(cloud.classification)[mask]])
    a=np.concatenate(hits);np.save(area/(dataset+'.npy'),a)
    r=np.linalg.norm(a[:,:2]-center,axis=1)
    for lo,hi in [(0,1),(1,2.5),(2.5,2.8),(2.8,3.05),(3.05,3.25),(3.25,3.5),(3.5,4.5),(4.5,6.5)]:
        hit=a[(r>=lo)&(r<hi)]
        print(dataset,lo,hi,len(hit),np.round(np.quantile(hit[:,2],[0,.1,.5,.9,1]),3) if len(hit) else None, Counter(hit[:,3]))
(area/'map-controls.json').write_text(json.dumps(dict(tile=tile.key,center=center.tolist(),outer_radius=rad,rings=rings,origin=origin.tolist()),indent=2))
