"""Replace separate Foothill fragments with a continuous fitted upper surface."""
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from package_projection_patches import run,shell
from part_roof_heights import FLIGHTS


def main():
    root=Path('build/foothill-unified-data');root.mkdir(exist_ok=True)
    cache=Path('build/projection-covered-data')
    d=Path('research/transfer/entrance-relief');rows=json.loads((d/'covered-roof-grades.json').read_bytes())
    src=json.loads((d/'foothill-platform.json').read_bytes());plane=src['plane']
    observed=shapely.from_wkb(Path('build/foothill-platform-data/upper.wkb').read_bytes())
    for r in rows:
        key=r['key'];name=key+'.npz'
        if key=='w24907719-patch-1':
            geo=np.load(cache/name);v=geo['vertices'];tri=geo['faces']
            original=shapely.union_all(shapely.polygons(v[tri,:2]))
            footprint=shapely.set_precision(original.union(observed),.005)
            # Limit edge simplification to five centimetres in plan.
            outline=footprint.simplify(.05,preserve_topology=True)
            parts=[];faces=[];offset=0
            for piece in shapely.get_parts(outline):
                if piece.area<.03:continue
                xy,f=trimesh.creation.triangulate_polygon(piece,engine='earcut')
                height=(xy-src['origin'])@plane[:2]+plane[2]
                parts.append(np.column_stack([xy,height]));faces.append(f+offset);offset+=len(xy)
            surf=trimesh.Trimesh(np.vstack(parts),np.vstack(faces),process=True)
            vertices,faces=surf.vertices,surf.faces
            body=shell(vertices,faces)
            np.savez_compressed(root/name,vertices=vertices,faces=faces)
            r['unified_surface']=dict(area_m2=outline.area,triangles=len(body.faces))
        elif not (root/name).exists():(root/name).symlink_to((cache/name).resolve())
        for fl in FLIGHTS:
            name=r['id']+'-'+fl+'.npz'
            if not (root/name).exists():(root/name).symlink_to((cache/name).resolve())
    out=Path('build/campus-foothill-unified')
    result=run(Path('build/campus-projection-joins'),out,root=root,rows=rows)
    (d/'foothill-unified-grades.json').write_text(json.dumps(result,indent=2))
    (out/'cameras.json').write_bytes(Path('build/campus-foothill-upper-infill/cameras.json').read_bytes())


if __name__=='__main__':main()
