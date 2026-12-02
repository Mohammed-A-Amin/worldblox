"""Test whether walk-timed hall nodes localize the marked courtyard access on level B."""
from pathlib import Path
import json
import re
import hashlib
import numpy as np
from shapely.geometry import LineString,Point
import trimesh
from worldblox.experiment import mesh_heights

cache=Path('.cache/courtyard-plan')

def variable(file,name):
    line=next(l for l in (cache/file).read_text().splitlines() if l.startswith('var '+name+' = '))
    literal=line.partition(' = ')[2].rstrip(';')
    return json.loads(re.sub(r'(?<=[{,])([a-z]+|[0-9]+):',r'"\1":',literal))

locations=variable('navigator3d.js','coords')
marks=variable('navigator.js','EDGEROOMS')
doors={}
for edge,rows in marks.items():
    a,b=[np.array([locations[node][k] for k in ('x','y','z')]) for node in edge.split()]
    for row in rows:
        doors.setdefault(row['n'],[]).append(a+(b-a)*row['t'])

# Door stations hand-read on the C-level rotated drawing. Project each entrance
# to the center of its hallway, where the mapper was walking.
groups={
 'west':{3210:(238,115),3214:(325,115),3218:(397,115),3222:(480,115),3226:(575,115),3228:(608,115)},
 'south':{3104:(143,565),3106:(143,517),3110:(143,434),3114:(143,350),3118:(143,267),3120:(143,229)},
 'east':{3404:(596,699),3408:(532,699),3410:(491,699),3412:(450,699),3414:(407,699),3416:(371,699)},
 'north':{3308:(720,229),3310:(720,274),3312:(720,309),3314:(720,362),3326:(720,597)}}
edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
corners=np.array([edges[f'r18934-e00{k}']['start'] for k in (30,29,28,31)])
# Crop and rotation are also used to inspect the individual door symbols.
draw=np.array([[229,615],[229,197],[637,197],[637,615]])
def affine(points):return np.column_stack((points,np.ones(len(points))))
to_map=np.linalg.lstsq(affine(draw),corners,rcond=None)[0]
A=[];B=[];sides=[]
for side,items in groups.items():
    for room,point in items.items():
        if str(room) not in doors:continue
        A.append(np.median(doors[str(room)],axis=0)[:2]);B.append([*point,1]@to_map);sides.append(side)
A=affine(np.array(A));B=np.array(B);sides=np.array(sides)
courtyard=np.r_[doors['Ishi Courtyard'][0][:2],1]
base=Path('build/berkeley-campus-court-coral')
manifest=json.loads((base/'manifest.json').read_bytes())
tile=next(r for r in manifest['tiles'] if r['id']=='r03_c03')
scene=trimesh.load_scene(base/tile['glb'],process=False)
origin=np.array(manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
def local_mesh(name):
    pose,key=scene.graph[name]
    assert np.allclose(pose[:3,:3],np.eye(3))
    return scene.geometry[key],origin+pose[:3,3]
shell,shift=local_mesh(next(n for n in scene.graph.nodes_geometry if '_r18934_' in n and n.endswith('_building')))
ground,ground_shift=local_mesh('r03_c03_ground')
nodes=[locations[k] for k in ('13','5')]
path=affine(np.array([[n['x'],n['y']] for n in nodes]))
def crossings(mapping):
    walk=LineString(path@mapping)
    results=[]
    for i in (28,29,30,31):
        e=edges[f'r18934-e00{i}']
        a=np.array(e['start']);axis=np.array(e['axis']);normal=np.array(e['outward'])
        wall=LineString([a,a+axis*e['length_m']]);pt=walk.intersection(wall)
        if pt.is_empty:continue
        xy=np.array(pt.coords[0])
        probe=xy+normal*.8
        floor=mesh_heights(ground,(probe-ground_shift[[0,2]])[None,:])[0]+ground_shift[1]
        ray=np.array([-normal[0],0,-normal[1]])
        start=np.array([probe[0],floor+1.65,probe[1]])-shift
        hit,_,_=shell.ray.intersects_location([start],[ray],multiple_hits=False)
        distance=float(np.linalg.norm(hit[0]-start)) if len(hit) else None
        results.append(dict(wall=i,along_m=wall.project(pt),xy=xy.tolist(),wall_hit_m=distance))
    return results

def estimate(mask):
    mapping=np.linalg.lstsq(A[mask],B[mask],rcond=None)[0]
    xy=courtyard@mapping
    walls=[]
    for key in (28,29,30,31):
        edge=edges[f'r18934-e00{key}']
        dx=xy-np.array(edge['start'])
        station=np.clip(dx@edge['axis'],0,edge['length_m'])
        point=np.array(edge['start'])+station*np.array(edge['axis'])
        walls.append((np.linalg.norm(point-xy),key,float(station),point.tolist()))
    walls.sort()
    return dict(route_crossings=crossings(mapping),hall_position_m=xy.tolist(),wall=walls[0][1],along_m=walls[0][2],
                hall_to_wall_m=walls[0][0],wall_position_m=walls[0][3],next_wall_m=walls[1][0],
                withheld_errors_m=np.linalg.norm(A[~mask]@mapping-B[~mask],axis=1).tolist())
report=dict(controls=len(A),all=estimate(np.ones(len(A),bool)),leave_one_hall_out={str(s):estimate(sides!=s) for s in np.unique(sides)},
            level_B_label='Ishi Courtyard',level_B_edge=[13,5],source='Dwinelle Navigator by Daniel Kessler; dwinelle-mapdata ODbL',
            campus_assembly=manifest['assembly_sha256'],hashes={k:hashlib.sha256((cache/k).read_bytes()).hexdigest() for k in ('navigator.js','navigator3d.js')})
print(json.dumps(report,indent=2))
