"""Read the material of each mapped deck path from the two complete exports."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def check(before,after):
    m=json.loads((after/'manifest.json').read_bytes());grid=Grid(m['bounds_wsen'])
    features,scenery,_=load_map(grid,Path('.cache/osm'))
    polygons={fid:p for fid,p,_ in features};ways={f.id:f for f in scenery.features}
    scenes=[trimesh.load_scene(p/'campus.glb',process=False) for p in (before,after)]
    report=[]
    for f in m['features']:
        deck=f['pieces'][0].get('walking_deck',{})
        if deck.get('status')!='fitted':continue
        for wid in deck['paths']:
            way=ways[wid];lines=shapely.get_parts(way.centerline.intersection(polygons[f['id']].buffer(-.15)))
            xy=np.vstack([shapely.get_coordinates(shapely.line_interpolate_point(line,np.arange(.2,line.length,.4))) for line in lines if line.length>.2])
            level=(xy-deck['center'])@deck['plane'][:2]+deck['plane'][2]
            counts=[]
            for scene in scenes:
                nodes=[n for n in scene.graph.nodes_geometry if n.rsplit('_',2)[-2]==way.material]
                pavers=_world_mesh(scene,nodes,np.array(m['assembled_origin_east_up_south_m']))
                eyes=np.column_stack((xy[:,0],level+.35,xy[:,1]))
                hits,ids,_=pavers.ray.intersects_location(eyes,np.tile([0,-1.,0],(len(xy),1)),multiple_hits=False)
                counts.append(int(sum(abs(hits[:,1]-level[ids])<.05)))
            report.append(dict(feature=f['id'],way=wid,material=way.material,stations=len(xy),before=counts[0],after=counts[1]))
    return report


if __name__=='__main__':print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
