"""Compare roof intersections and UVs on the repacked building at fixed plan positions."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh


def check(base,other,feature='r6411209'):
    data=[]
    for path in [base,other]:
        manifest=json.loads((path/'manifest.json').read_bytes())
        owner=next(f['owner'] for f in manifest['features'] if f['id']==feature)
        tile=next(t for t in manifest['tiles'] if t['id']==owner)
        scene=trimesh.load_scene(path/tile['glb'],process=False)
        node=next(n for n in scene.graph.nodes_geometry if ('_'+feature+'_') in n and n.endswith('_building'))
        tf,key=scene.graph[node]
        mesh=scene.geometry[key].copy();mesh.apply_transform(tf)
        if not data:
            x,z=np.meshgrid(*[np.arange(lo+.239,hi,.48) for lo,hi in mesh.bounds[:,[0,2]].T])
            eyes=np.column_stack((x.ravel(),np.full(x.size,mesh.bounds[1,1]+5),z.ravel()))
        points,ids,faces=mesh.ray.intersects_location(eyes,np.tile([0,-1.,0],(len(eyes),1)),multiple_hits=False)
        height=np.full(len(eyes),np.nan);height[ids]=points[:,1]
        bary=trimesh.triangles.points_to_barycentric(mesh.triangles[faces],points)
        uv=np.full((len(eyes),2),np.nan);uv[ids]=(mesh.visual.uv[mesh.faces[faces]]*bary[:,:,None]).sum(axis=1)
        data.append((height,uv))
    a,b=data
    return dict(rooftop_positions=int(np.isfinite(a[0]).sum()),coverage_changes=int((np.isfinite(a[0])!=np.isfinite(b[0])).sum()),
                changed_samples=[dict(xz_m=eyes[i,[0,2]].tolist(),before_m=float(a[0][i]) if np.isfinite(a[0][i]) else None,after_m=float(b[0][i]) if np.isfinite(b[0][i]) else None) for i in np.flatnonzero(np.isfinite(a[0])!=np.isfinite(b[0]))],
                top_changes_over_cm=int(np.sum(abs(a[0]-b[0])>.01)),worst_height_location_m=eyes[np.nanargmax(abs(a[0]-b[0])),[0,2]].tolist(),
                max_height_change_m=float(np.nanmax(abs(a[0]-b[0]))),max_uv_change=float(np.nanmax(abs(a[1]-b[1]))))


if __name__=='__main__':
    args=sys.argv[1:]
    print(json.dumps(check(Path(args[0]),Path(args[1]),*args[2:]),indent=2))
