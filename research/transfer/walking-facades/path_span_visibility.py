"""Check whether lowering pedestrian surfacing exposes another exported solid above it."""
from pathlib import Path
import json
import sys

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json


def run(base, out):
    manifest=json.loads((out/"manifest.json").read_bytes())
    rows=json.loads((out/"path-span-grade.json").read_bytes())["rows"]
    checks=[]
    for tile in manifest["tiles"]:
        names={r["node"] for r in rows if r["tile"]==tile["id"]}
        if not names:continue
        origin=np.asarray(manifest["assembled_origin_east_up_south_m"])+tile["translation_in_assembled_m"]
        scenes=[trimesh.load_scene(p/tile["glb"],process=False) for p in (base,out)]
        for name in sorted(names):
            old,new=[_world_mesh(scene,[name],origin) for scene in scenes]
            changed=np.any(abs(old.triangles[:,:,1]-new.triangles[:,:,1])>.003,axis=1)&(old.face_normals[:,1]>.1)
            tri=old.triangles[changed]
            # Centroids and samples toward each corner cover changed edges and narrow triangles.
            mid=tri.mean(axis=1)
            points=np.concatenate([mid]+[.75*tri[:,k]+.25*mid for k in range(3)])
            xy=points[:,[0,2]]
            a,b=[mesh_heights(mesh,xy) for mesh in (old,new)]
            active=(a-b)>.003
            xy,a,b=xy[active],a[active],b[active]
            occluded={}
            for other in scenes[1].graph.nodes_geometry:
                if other==name:continue
                mesh=_world_mesh(scenes[1],[other],origin)
                low,high=mesh.bounds[:,[0,2]]
                inside=np.all((xy>=low)&(xy<=high),axis=1)
                if not inside.any():continue
                z=mesh_heights(mesh,xy[inside])
                count=np.count_nonzero((z<a[inside]-.001)&(z>b[inside]+.001))
                if count:occluded[other]=int(count)
            checks.append(dict(mesh=name,changed_face_probes=len(xy),new_overlaps=occluded))
    write_json(out/"path-span-visibility.json",checks)
    print(sum(c["changed_face_probes"] for c in checks),[(c["mesh"],c["new_overlaps"]) for c in checks if c["new_overlaps"]])

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
