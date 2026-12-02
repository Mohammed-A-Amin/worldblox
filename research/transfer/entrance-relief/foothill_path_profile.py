"""Inspect neighboring pavement elevations and classified survey ground along intersecting Foothill paths."""
import json
from pathlib import Path
import numpy as np
import shapely
from scipy.spatial import cKDTree
from part_roof_heights import Grid,load_map,extract,FLIGHTS
from worldblox.terrain import TerrainFaces


def run():
    root=Path('build/campus-coverage-preserving-roofs')
    grid=Grid();_,scene,_=load_map(grid,Path('.cache/osm'))
    tile=next(t for t in grid.tiles() if t.key=='r00_c06')
    ground=TerrainFaces(tile.bounds,np.load(root/'terrain'/('r00_c06.npy')))
    patch=np.load('build/projection-covered-data/w24907719-patch-1.npz');v=patch['vertices'];f=patch['faces']
    area=shapely.union_all(shapely.polygons(v[f,:2]));region=area.buffer(18)
    datasets=[]
    for flight in FLIGHTS:
        store=root/(flight+'-foothill-ground.npz')
        if not store.exists():np.savez_compressed(store,points=extract(grid,region,flight,classes=(2,),point_source_ids=True))
        p=np.load(store)['points'];datasets.append((p,cKDTree(p[:,:2])))
    rows=[]
    for i in scene.index.query(area,predicate='intersects'):
        obj=scene.features[i]
        if obj.kind!='road' or obj.tags.get('highway')!='footway':continue
        line=obj.centerline
        seg=line.intersection(region).intersection(tile.polygon)
        for section in shapely.get_parts(seg):
            if section.geom_type!='LineString':continue
            distance=np.arange(0,section.length,.5)
            xy=np.array([section.interpolate(s).coords[0] for s in distance]);sites=[]
            for pt,z,d in zip(xy,ground.height(xy),distance):
                item=dict(distance_m=d,xy=pt.tolist(),in_patch=bool(area.covers(shapely.Point(pt))),terrain_m=z)
                for label,(cloud,tree) in zip(['primary','held'],datasets):
                    ix=tree.query_ball_point(pt,.65);item[label]=dict(n=len(ix),median_ground_m=float(np.median(cloud[ix,2])) if ix else None)
                sites.append(item)
            rows.append(dict(tags=obj.tags,sites=sites))
    return rows


if __name__=='__main__':print(json.dumps(run(),indent=2))
