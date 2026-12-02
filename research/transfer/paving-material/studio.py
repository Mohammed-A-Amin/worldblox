"""Package a generated tile and position the local Studio preview at its walking camera."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh
from scripts.preview_south_hall import pack_glb


def run(base,tile,out):
    m=json.loads((base/'manifest.json').read_bytes())
    row=next(r for r in m['tiles'] if r['id']==tile)
    camera=json.loads((base/'cameras.json').read_bytes())[-1]
    center=np.array(row['translation_in_assembled_m'])
    camera={k:((np.array(camera[k])-center)/m['meters_per_stud']).tolist() for k in ('eye','target')}
    out.mkdir(exist_ok=True,parents=True)
    scene=trimesh.load_scene(base/row["glb"],process=False)
    brick, = [name for name in scene.graph.nodes_geometry if name.startswith(tile+"_brick_")]
    info=pack_glb(base/row['glb'],out/'Berkeley Plaza.rbxlx',preview=dict(title='Worldblox | Berkeley plaza',camera=camera,checkSurface=brick))
    if info['sha256']!=row['sha256']:raise ValueError("Tile checksum mismatch")
    shutil.copyfile('scripts/preview_south_hall.luau',out/'preview.luau')
    print(len(info['meshes']),sum(x['faces'] for x in info['meshes']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('tile');p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
