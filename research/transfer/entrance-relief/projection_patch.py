"""Recover sloping roof edges around horizontal detections from agreeing flight strips."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from scipy.spatial import Delaunay
from part_roof_heights import FLIGHTS,Grid,load_map


def reconstruct(points, seeds, footprint, tile):
    near=shapely.union_all(seeds).buffer(4)
    p=points[shapely.contains_xy(near,*points[:,:2].T)&(points[:,3]==1)]
    cells,index=np.unique(np.floor(p[:,:2]/.4).astype(int),axis=0,return_inverse=True)
    split=np.split(np.argsort(index),np.cumsum(np.bincount(index))[:-1])
    verts=[]
    for indices in split:
        q=p[indices]
        groups=[q[q[:,5]==k,2] for k in np.unique(q[:,5])]
        levels=[np.median(g) for g in groups if len(g)>=2 and np.ptp(g)<1.]
        if len(levels)<2 or np.ptp(levels)>.4:continue
        verts.append([*np.median(q[:,:2],axis=0),np.median(levels)])
    if len(verts)<4:return []
    v=np.array(verts)
    faces=Delaunay(v[:,:2]).simplices
    e=np.roll(v[faces],1,axis=1)-v[faces]
    length=np.linalg.norm(e[:,:,:2],axis=2)
    normal=np.cross(e[:,0],e[:,1])
    keep=(length.max(axis=1)<.88)&(abs(normal[:,2])>np.linalg.norm(normal[:,:2],axis=1)*.75)
    m=trimesh.Trimesh(v,faces[keep],process=False)
    patches=[]
    for patch in m.split(only_watertight=False):
        if len(patch.faces)<30:continue
        tri=patch.vertices[patch.faces]
        area=shapely.union_all(shapely.polygons(tri[:,:,:2]))
        if area.area<5 or area.distance(footprint)>.65 or near.boundary.distance(area)<.25 or area.distance(tile.boundary)<.1:continue
        if max((area.intersection(s).area for s in seeds),default=0)<3:continue
        patches.append(patch)
    return patches


def run(root=Path('build/wall-projection-transfer'), records=None):
    features,_,_=load_map(Grid(),Path('.cache/osm'))
    polys={fid:p for fid,p,_ in features}
    tiles={t.key:t for t in Grid().tiles()}
    rows=[]
    if records is None:
        records=json.loads(Path('research/transfer/entrance-relief/wall-projection-transfer.json').read_bytes())
    for rec in records:
        fid=rec['id']
        # Attachment and area filter uses the primary flight only.
        seeds=[shapely.from_wkb((root/(r['key']+'.wkb')).read_bytes()) for r in rec['candidates'] if r['area_m2']>10 and r['edge_attached_m']>2.]
        if not seeds:continue
        p=np.load(root/(fid+'-'+FLIGHTS[0]+'.npz'))['points']
        for i,patch in enumerate(reconstruct(p,seeds,polys[fid],tiles[rec['owner']].polygon)):
            key=fid+'-patch-'+str(i)
            np.savez_compressed(root/(key+'.npz'),vertices=patch.vertices,faces=patch.faces)
            rows.append(dict(name=rec['name'],id=fid,key=key,owner=rec['owner'],faces=len(patch.faces),area_m2=patch.area,
                             height_range_m=patch.bounds[:,2].tolist()))
    return rows


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
