"""Straighten boundaries only on locally planar patches, testing any infill against the survey."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from package_projection_patches import shell,run
from part_roof_heights import FLIGHTS


def regularize(src,cloud,*,retain_coverage=False):
    verts=src['vertices'];faces=src['faces'];origin=verts[:,:2].mean(0)
    design=np.column_stack([verts[:,:2]-origin,np.ones(len(verts))])
    plane=np.linalg.lstsq(design,verts[:,2],rcond=None)[0]
    residual=np.quantile(abs(design@plane-verts[:,2]),.9)
    if residual>.09:return None
    original=shapely.union_all(shapely.polygons(verts[faces,:2]))
    smooth=original.buffer(.28,join_style='mitre').buffer(-.28,join_style='mitre').simplify(.15,preserve_topology=True)
    if retain_coverage:
        smooth=shapely.set_precision(original.union(smooth),.002).simplify(.001, preserve_topology=True)
    simpler=[g for g in shapely.get_parts(smooth) if g.geom_type=='Polygon' and g.area>.01]
    moved=original.symmetric_difference(smooth)
    pts=cloud[shapely.contains_xy(moved.buffer(.35),*cloud[:,:2].T)]
    valid=abs((pts[:,:2]-origin)@plane[:2]+plane[2]-pts[:,2])<.25
    tree=cKDTree(pts[valid,:2])
    added=smooth.difference(original)
    if added.area>.04:
        x,z=added.bounds[:2];X,Z=np.meshgrid(np.arange(x,added.bounds[2]+.1,.1),np.arange(z,added.bounds[3]+.1,.1))
        xy=np.column_stack([X.ravel(),Z.ravel()]);xy=xy[shapely.contains_xy(added,*xy.T)]
        if len(xy) and np.any(tree.query(xy)[0]>.4):return None
    if original.difference(smooth).area>original.area*.035:return None
    vertices=[];triangles=[];offset=0
    for geom in simpler:
        xy,idx=trimesh.creation.triangulate_polygon(geom,engine='earcut')
        z=(xy-origin)@plane[:2]+plane[2]
        vertices.append(np.column_stack([xy,z]));triangles.append(idx+offset);offset+=len(xy)
    if not triangles:return None
    v=np.vstack(vertices);f=np.vstack(triangles)
    mesh=trimesh.Trimesh(v,f,process=True)
    v,f=mesh.vertices,mesh.faces
    try:
        solid=shell(v,f)
    except ValueError:
        return None
    if len(solid.faces)>=len(shell(verts,faces).faces):return None
    return v,f,dict(plane_residual_p90_m=float(residual),added_m2=added.area,removed_m2=original.difference(smooth).area,
                    original_triangles=len(shell(verts,faces).faces),new_triangles=len(solid.faces))


def main(retain_coverage=False):
    d=Path('research/transfer/entrance-relief')
    cache=Path('build/projection-holdout-joins-data')
    root=Path('build/projection-covered-data' if retain_coverage else 'build/projection-straight-data');root.mkdir(exist_ok=True)
    rows=json.loads((d/'holdout-join-results.json').read_bytes())
    for r in rows:
        src=np.load(cache/(r['key']+'.npz'));cloud=np.load(cache/(r['id']+'-'+FLIGHTS[0]+'.npz'))['points']
        result=regularize(src,cloud,retain_coverage=retain_coverage)
        if result is None:v,f=src['vertices'],src['faces'];r['straightened']=None
        else:v,f,r['straightened']=result
        np.savez_compressed(root/(r['key']+'.npz'),vertices=v,faces=f)
        for flight in FLIGHTS:
            name=r['id']+'-'+flight+'.npz'
            if not (root/name).exists():(root/name).symlink_to((cache/name).resolve())
    out=Path('build/campus-coverage-preserving-roofs' if retain_coverage else 'build/campus-regularized-roof-edges')
    grades=run(Path('build/campus-projection-joins'),out,root=root,rows=rows)
    (d/('covered-roof-grades.json' if retain_coverage else 'regularized-roof-grades.json')).write_text(json.dumps(grades,indent=2))
    cams=json.loads(Path('build/campus-projection-holdout/cameras.json').read_bytes())
    names={r['name'] for r in rows if r['straightened']}
    (out/'cameras.json').write_text(json.dumps([r for r in cams if r['name'] in names]))


if __name__=='__main__':
    import sys
    main('--retain-coverage' in sys.argv)
