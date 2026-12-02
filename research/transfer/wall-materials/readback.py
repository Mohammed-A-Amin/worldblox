"""Compare actual corner colors and positions in the two assemblies and affected tiles."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh


def run(base,out):
    meta=json.loads((out/'sources.json').read_bytes())
    names=list(meta['tagged_wall_palette']['walls'])+list(meta['upper_path_doors']['doors'])
    scenes=[trimesh.load_scene(folder/'campus.glb',process=False) for folder in (base,out)]
    result={}
    for n in names:
        tile=trimesh.load_scene(out/'tiles'/(n[:7]+'.glb'),process=False)
        old,new,local=[scene.geometry[scene.graph[n][1]] for scene in (*scenes,tile)]
        assert np.array_equal(old.triangles,new.triangles)
        assert np.array_equal(local.triangles,new.triangles)
        colors=new.visual.vertex_colors[new.faces]
        assert np.array_equal(local.visual.vertex_colors[local.faces],colors)
        changed=(old.visual.vertex_colors[old.faces]!=colors).any(axis=(1,2))
        row=result[n]=dict(changed_triangles=int(changed.sum()),total=len(new.faces))
        if '_upper_door_' in n:
            row['colors']=np.unique(colors.reshape(-1,4),axis=0).tolist()
            assert row['colors']==[[20,20,18,255],[32,29,22,255]]
        else:
            assert not changed[new.face_normals[:,1]>.01].any()
            assert (colors[changed]==[121,118,104,255]).all()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','out','report'):p.add_argument(k,type=Path)
    a=p.parse_args();a.report.write_text(json.dumps(run(a.base,a.out),indent=2)+'\n')
