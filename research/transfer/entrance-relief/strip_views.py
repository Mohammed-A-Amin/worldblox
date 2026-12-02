"""Sample pedestrian-route viewpoints around the roof vertices the generator actually moved."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

out,base,report=map(Path,sys.argv[1:4])
org=np.array(json.loads((out/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
scenes=[trimesh.load_scene(p/'campus.glb',process=False) for p in (base,out)]
grid=Grid(); buildings,scene,_=load_map(grid,Path('.cache/osm'))
survey=prepare_survey(grid,Path('.cache/worldblox'))
records=[]
for row in json.loads(report.read_bytes()):
    if not row.get('vertices_changed') or row['building'] not in sys.argv[4:]:continue
    node=row['node'];v=[]
    for sc in scenes:
        t,k=sc.graph[node];v.append(sc.geometry[k].vertices+t[:3,3])
    ix=np.flatnonzero(abs(v[0][:,1]-v[1][:,1])>.30)
    if not len(ix):continue
    _,ix2=np.unique(v[0][ix].round(3),axis=0,return_index=True);ix=ix[ix2]
    targets=v[0][ix]+[0,.04,0]
    center=np.mean(targets,axis=0);pt=Point((center+org)[[0,2]])
    cameras=[]
    for i in scene.index.query(pt.buffer(75),predicate='intersects'):
        obj=scene.features[i]
        if obj.kind!='road' or obj.tags.get('highway') not in ('path','footway','pedestrian'):continue
        for d in np.arange(.3,obj.centerline.length,4.):
            x,z=obj.centerline.interpolate(d).coords[0]
            dist=pt.distance(Point(x,z))
            if not 12<dist<75:continue
            eye=np.array([x,survey.ground(x,z)+1.65,z])-org
            if np.isfinite(eye).all():cameras.append(eye.tolist())
    records.append(dict(name=row['building'],node=node,cameras=cameras,targets=targets.tolist()))
(out/'route-cameras.json').write_text(json.dumps(records))
