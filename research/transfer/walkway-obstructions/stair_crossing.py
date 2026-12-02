"""Identify exported tread components by their mapped plan shape and grade survey support."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import box
from shapely.ops import substring

from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map


def match(folder, way, owner, matched_vertices=None):
    m = json.loads((folder/'manifest.json').read_bytes())
    tile = next(t for t in m['tiles'] if t['id'] == owner)
    g = Grid(m['bounds_wsen'])
    _,sc,source = load_map(g,Path('.cache/osm'),building_passages=True)
    assert source['responses_sha256'] == json.loads((folder/'sources.json').read_bytes())['map']['responses_sha256']
    stair = next(f for f in sc.features if f.id == way)
    line = stair.centerline
    count = _stair_count(stair)
    width = stair.geometry.area / line.length
    region = box(*tile['bounds_east_south_m'])
    runs = [substring(line,i/count,(i+1)/count,normalized=True).buffer(width/2, cap_style='flat',join_style='round',quad_segs=3).intersection(region) for i in range(count)]
    scene = trimesh.load_scene(folder/tile['glb'],process=False)
    origin = np.array(m['assembled_origin_east_up_south_m']) + tile['translation_in_assembled_m']
    observations = {flight:extract(g,stair.geometry.buffer(2),flight,classes=(0,1,2,6,8))
                    for flight in ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')}
    found=[]
    for n in scene.graph.nodes_geometry:
        if n.rsplit('_',2)[-2] != stair.material:continue
        tf,k = scene.graph[n]
        mesh=scene.geometry[k].copy()
        mesh.apply_transform(tf)
        mesh.apply_translation(origin)
        for component in mesh.split(only_watertight=False):
            bounds=component.bounds[:,[0,2]]
            if not box(*bounds.ravel()).intersects(stair.geometry):continue
            tops=component.triangles[component.face_normals[:,1]>.99]
            if not len(tops):continue
            shape=shapely.union_all(shapely.polygons(tops[:,:,[0,2]]))
            if shape.area<=0:continue
            i=max(range(count),key=lambda j:shape.intersection(runs[j]).area)
            overlap=shape.intersection(runs[i]).area/shape.union(runs[i]).area
            if overlap<.97:continue
            if matched_vertices is not None:
                matched_vertices[i] = component.vertices.copy()
            h=float(np.median(tops[:,:,1]))
            samples={}
            for flight,pts in observations.items():
                z=pts[shapely.contains_xy(shape,pts[:,0],pts[:,1]),2]
                samples[flight]=dict(total=len(z),within_25cm=int(sum(abs(z-h)<.25)),below_tread_50cm=int(sum(z<h-.5)),
                                      low_heights=z[z<h+2].round(2).tolist())
            found.append(dict(tread=i,owner=n,top_m=h,plan_iou=overlap,observations=samples))
    return dict(way=way,tags=stair.tags,count=count,width_m=width,ends=list(line.coords),treads=sorted(found,key=lambda r:r['tread']))


if __name__=='__main__':
    print(json.dumps(match(Path('build/campus-evans-covered-ring'),'w1381840388','r01_c05'),indent=2))
