"""Attribute the two mapped spans to cached surveys and frozen packed triangles."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import laspy
import numpy as np
from shapely import LineString, Point
import trimesh

from benchmark_native import geometry_columns, load_place, once
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'ground-photo-campus-v20-verified'
FLIGHTS = ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')
MANIFEST = json.loads((BASE/'Rebuilt/geometry/manifest.json').read_bytes())
GRID = Grid(MANIFEST['bounds_wsen'])
ORIGIN = np.asarray(MANIFEST['assembled_origin_east_up_south_m'])
IDS = (1224670945, 1224670947)
ELEMENTS = json.loads(Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json').read_bytes())['elements']
NODES = {e['id']: e for e in ELEMENTS if e['type']=='node'}
WAYS = {e['id']: e for e in ELEMENTS if e['type']=='way' and 'nodes' in e}

def line(way):
    return LineString([GRID.project(NODES[n]['lon'], NODES[n]['lat']) for n in way['nodes']])

def cloud(dataset, route):
    bounds = route.buffer(7).bounds
    x,y = _mercator(*GRID.lonlat(np.array(bounds[::2]), np.array(bounds[1::2])))
    bbox = (x.min(),y.min(),x.max(),y.max())
    raw = Path('.cache/worldblox/survey/raw')/dataset
    cube = json.loads((raw/'ept.json').read_bytes())['bounds']
    paths = sorted(p for p in (raw/'ept-data').glob('*.laz') if _intersects(p.stem,bbox,cube))
    def read(path):
        las = laspy.read(path)
        xx,yy = np.asarray(las.x),np.asarray(las.y)
        good = (xx>=bbox[0])&(xx<=bbox[2])&(yy>=bbox[1])&(yy<=bbox[3])&~np.asarray(las.withheld,dtype=bool)
        lon,lat = np.degrees(xx[good]/GEODETIC_RADIUS),np.degrees(np.arctan(np.sinh(yy[good]/GEODETIC_RADIUS)))
        return np.column_stack([*GRID.project(lon,lat),np.asarray(las.z)[good],np.asarray(las.classification)[good]])
    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.concatenate(list(pool.map(read,paths))), [p.stem for p in paths]

def packed_hits(packed, route, xy):
    meta,_,blobs,*_ = packed
    tiles = {t.key for t in GRID.tiles() if t.polygon.intersects(Point(route.centroid).buffer(18))}
    hits = [[] for _ in xy]
    lo,hi = xy.min(axis=0),xy.max(axis=0)
    for row in meta['meshes']:
        if row['node'].removeprefix('Collision-')[:7] not in tiles:
            continue
        tri = (geometry_columns(row,blobs[row['key']])[0].astype(float)+row['center'])*meta['metersPerStud']+ORIGIN
        xz = tri[:,:,[0,2]]
        keep = ((xz.min(axis=1)<=hi)&(xz.max(axis=1)>=lo)).all(axis=1)
        if not keep.any():
            continue
        vertices = tri[keep].reshape(-1,3)
        mesh = trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
        pts,ri,_ = mesh.ray.intersects_location(np.column_stack((xy[:,0],np.full(len(xy),200),xy[:,1])),
                                                  np.tile([0,-1,0],(len(xy),1)),multiple_hits=True)
        for p,i in zip(pts,ri,strict=True):
            hits[i].append([round(p[1],4),row['node'],bool(row.get('walkable')),bool(row.get('collisionProxy')),row['key']])
    return [sorted(h,reverse=True) for h in hits]

def main():
    packed = load_place(once(BASE))
    for pid in IDS:
        way = WAYS[pid]
        route = line(way)
        start,end = np.asarray(route.coords)[[0,-1]]
        length = np.linalg.norm(end-start)
        axis = (end-start)/length
        across = np.array([-axis[1],axis[0]])
        stations = np.r_[np.arange(-2.5,length+2.6,.5),length]
        offsets = np.arange(-2,2.1,.5)
        xy = (start+stations[:,None,None]*axis+offsets[None,:,None]*across).reshape(-1,2)
        hits = packed_hits(packed,route,xy)
        survey = {}
        for dataset in FLIGHTS:
            returns,tiles = cloud(dataset,route)
            delta = returns[:,:2]-start
            framed = np.c_[delta@axis,delta@across,returns[:,2:]]
            np.savez_compressed(HERE/f'{pid}-{dataset}.npz',points=framed)
            survey[dataset] = dict(returns=len(returns),ept_nodes=tiles)
        joins = {}
        for nid in (way['nodes'][0],way['nodes'][-1]):
            joins[nid] = [{'way':k,'tags':v.get('tags',{}),'coordinates':list(line(v).coords)} for k,v in WAYS.items()
                          if k!=pid and nid in v['nodes'] and v.get('tags',{}).get('highway')]
        record = dict(way=way,centerline=list(route.coords),endpoints_lonlat=[[NODES[n]['lon'],NODES[n]['lat']] for n in (way['nodes'][0],way['nodes'][-1])],
                      length_m=length,joins=joins,survey=survey,stations=stations.tolist(),offsets=offsets.tolist(),hits=hits)
        (HERE/f'{pid}-probe.json').write_text(json.dumps(record,indent=2)+'\n')
        print(pid,length,record['endpoints_lonlat'],way['tags'],[(k,[v['way'] for v in a]) for k,a in joins.items()],flush=True)

if __name__=='__main__':
    main()
