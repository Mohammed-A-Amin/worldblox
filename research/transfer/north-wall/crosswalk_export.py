"""Place pavement-return rectangles on ray-tested asphalt in an exported campus scene."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import trimesh
from shapely.geometry import Polygon
from paint_registration import rectangles
from worldblox.experiment import mesh_heights
from worldblox.mapdata import _draped
sys.path.append(str(Path(__file__).resolve().parents[1]/'world-feature-inventory'))
from package_hedges import RoofAssembly,append_mesh


def run(base,manifest,out):
    info=json.loads(manifest.read_bytes());origin=np.array(info['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    layers={}
    for name in scene.graph.nodes_geometry:
        if not name.startswith('r00_c04_'):continue
        t,k=scene.graph[name]
        layers[name]=(scene.geometry[k],origin+t[:3,3])
    def surface(xy,token):
        z=np.full(len(xy),np.nan)
        for key,(m,off) in layers.items():
            if token in key:z=np.fmax(z,mesh_heights(m,xy-off[[0,2]])+off[1])
        return z
    def ground(xy):
        return np.fmax(surface(xy,'_asphalt_'),np.fmax(surface(xy,'_ground'),surface(xy,'_concrete_')))
    seen=set();meshes=[];records=[]
    rects=rectangles()
    for x,z in [(586,345),(562,350),(441,372),(416,376)]:
        for ordinal in range(13):
            expected=np.array([x-1.87*ordinal,z-12.1*ordinal])
            r=min(rects,key=lambda r:np.linalg.norm(r[0]-expected))
            if np.linalg.norm(expected-r[0])>4 or r[0] in seen:continue
            seen.add(r[0])
            points=np.array([553.,5.])+cv2.boxPoints(r)*.1
            center=points.mean(axis=0)
            xy=np.vstack((center,points))
            state='placed'
            if not np.all(np.isfinite(surface(xy,'_asphalt_'))):state='incomplete asphalt'
            elif np.any(np.isfinite(surface(xy,'_paint_white_'))):state='existing paint'
            elif np.max(ground(xy)-surface(xy,'_asphalt_'))>.04:state='other surface above road'
            if state=='placed':
                poly=Polygon(points);mesh=_draped(poly,None,.014,fixed_height=ground,thickness=.008)
                meshes.append(mesh)
            records.append(dict(center=center.tolist(),state=state,outline=points.tolist()))
    merged=trimesh.util.concatenate(meshes)
    ground_name='r00_c04_ground';merged.apply_translation(-layers[ground_name][1])
    merged.visual.vertex_colors=[225,224,209,255]
    raw=RoofAssembly((base/'campus.glb').read_bytes())
    node='r00_c04_survey_crosswalk'
    append_mesh(raw,node,merged,ground_name)
    out.mkdir();raw.write(out/'campus.glb')
    check=trimesh.load_scene(out/'campus.glb',process=False)
    t,k=check.graph[node];off=origin+t[:3,3]
    xy=np.array([v['center'] for v in records if v['state']=='placed'])
    z=mesh_heights(check.geometry[k],xy-off[[0,2]])+off[1]
    for v,clearance in zip((r for r in records if r['state']=='placed'),z-ground(xy),strict=True):
        v['clearance_m']=float(clearance)
    center=xy.mean(axis=0);eye=center+[5,7];target=center-[2,1]
    cam=dict(eye=([eye[0],ground(eye[None,:])[0]+1.65,eye[1]]-origin).tolist(),target=([target[0],ground(target[None,:])[0],target[1]]-origin).tolist())
    (out/'cameras.json').write_text(json.dumps([cam]))
    return records


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
