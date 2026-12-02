"""Check prior and trial top surfaces at exactly the same independent survey locations."""
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from part_roof_heights import FLIGHTS,mesh_heights


def run(base,after):
    region=shapely.from_wkb(Path('build/oxford-wall-evidence/outline.wkb').read_bytes())
    p=np.load(base/(FLIGHTS[1]+'-oxford-ledge.npz'))['points']
    pts=p[shapely.contains_xy(region,*p[:,:2].T)]
    rows=[]
    for folder in (base,after):
        manifest=json.loads((folder/'manifest.json').read_bytes())
        tile=next(r for r in manifest['tiles'] if r['id']=='r00_c00')
        origin=np.array(manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        sc=trimesh.load_scene(folder/tile['glb'],process=False)
        xy=pts[:,:2]-origin[[0,2]]
        h=np.full(len(xy),np.nan)
        for node in sc.graph.nodes_geometry:
            t,k=sc.graph[node];mesh=sc.geometry[k].copy();mesh.apply_transform(t)
            lo,hi=mesh.bounds[:,[0,2]]
            if np.any(xy.max(0)<lo) or np.any(xy.min(0)>hi):
                continue
            h=np.fmax(h,mesh_heights(mesh,xy)+origin[1])
        err=abs(h-pts[:,2])
        rows.append(dict(build=folder.name,pairs=int(np.isfinite(err).sum()),within_25cm=int((err<.25).sum()),
                         median_abs_m=float(np.nanmedian(err)),p90_abs_m=float(np.nanquantile(err,.9))))
    return rows


if __name__=='__main__':
    print(json.dumps(run(Path('build/greenhouse-surveyed-ridges'),Path('build/oxford-surveyed-ledge')),indent=2))
