"""Check whether echoes immediately above and below an inferred groove return to the outer wall."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from trial import frame,grade


def run(base,feature,prefix,measured):
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    m=json.loads((base/'manifest.json').read_bytes())
    name,=[n for n in scene.graph.nodes_geometry if '_'+feature+'_' in n and n.endswith('_building')]
    t,k=scene.graph[name]
    result={}
    for wall,r in json.loads(measured.read_bytes()).items():
        if not r['horizontal_sections']:continue
        checks=[]
        for flight in (0,1):
            data=np.load(f'{prefix}-{flight}-{wall}.npz')
            shell=scene.geometry[k].copy()
            shell.apply_transform(frame(data)@trimesh.transformations.translation_matrix(m['assembled_origin_east_up_south_m'])@t)
            for row in r['horizontal_sections']:
                a,b=row['station_m'];low,high=row['height_m']
                for edge,h0,h1 in [('below',low-1.,low),('above',high,high+1.)]:
                    mask=(data['st']>=a)&(data['st']<=b)&(data['z']>h0)&(data['z']<h1)
                    q={key:data[key][mask] for key in ('st','z','side')}
                    if not len(q['z']):continue
                    original=grade(shell,q,h0,h1)
                    back=np.interp(q['st'],[a,b],row['back_depth_m'])-q['side']
                    valid=np.isfinite(original)
                    checks.append(dict(flight=flight,station_m=[a,b],height_m=[low,high],edge=edge,
                        usable=int(valid.sum()),near_outer=int((abs(original[valid])<.25).sum()),
                        near_back=int((abs(back[valid])<.25).sum())))
        result[wall]=checks
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('feature');p.add_argument('prefix');p.add_argument('measured',type=Path)
    p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.base,a.feature,a.prefix,a.measured),indent=2)+'\n')
