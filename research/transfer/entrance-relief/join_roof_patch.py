"""Extend patch top triangles to a nearby host only along survey-supported, outward-facing edges."""
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from part_roof_heights import FLIGHTS,mesh_heights
from package_projection_patches import shell


def connect(data,host,off,points):
    v=data['vertices'].copy();f=data['faces'].copy()
    tri=v[f];reverse=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]<0
    f[reverse]=f[reverse,::-1]
    edges=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,first,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=edges[first[counts==1]]
    ids=np.unique(boundary);local=v[ids][:,[0,2,1]]-off
    closest,dist,_=trimesh.proximity.closest_point(host,local)
    valid=(dist>.03)&(dist<1.25)&(abs(closest[:,1]-local[:,1])<.35)&~host.contains(local)
    # The outer side of a CCW triangle boundary is on its right.
    target={i:(q+off)[[0,2,1]] for i,q in zip(ids[valid],closest[valid])}
    survey=cKDTree(points[:,:2]);new_vertices=[];add=[];assigned={};panels=[]
    patch=shell(v,f)
    for a,b in boundary:
        if a not in target or b not in target:continue
        qa,qb=target[a],target[b];edge=v[b,:2]-v[a,:2]
        right=np.array([edge[1],-edge[0]])/np.linalg.norm(edge)
        if min((qa[:2]-v[a,:2])@right,(qb[:2]-v[b,:2])@right)<.035:continue
        poly=Polygon([v[a,:2],qa[:2],qb[:2],v[b,:2]])
        if not poly.is_valid or poly.area<.015:continue
        if any(poly.intersection(prev).area>.001 for prev in panels):continue
        xy=np.array([(1-t)*((1-s)*v[a]+s*v[b])+t*((1-s)*qa+s*qb)
                     for s in (.2,.5,.8) for t in (.3,.7)])
        if np.any(np.isfinite(mesh_heights(patch,xy[:,:2]))):continue
        support=set()
        for sample in xy:
            nearby=points[survey.query_ball_point(sample[:2],.24)]
            aligned=nearby[abs(nearby[:,2]-sample[2])<.28]
            if not len(aligned):break
            support.update(aligned[:,5])
        else:
            if len(support)<2:continue
            for i,q in [(a,qa),(b,qb)]:
                if i not in assigned:
                    assigned[i]=len(v)+len(new_vertices);new_vertices.append(q)
            add.extend([[a,assigned[a],assigned[b]],[a,assigned[b],b]])
            panels.append(poly)
    if not add:return None
    vertices=np.vstack([v,new_vertices]);faces=np.vstack([f,add])
    body=shell(vertices,faces)
    return vertices,faces,dict(added_strips=len(panels),added_plan_area_m2=sum(p.area for p in panels),triangles=len(body.faces))


def main(baseline=Path('build/campus-spectral-projections'), cache=Path('build/wall-projection-transfer'),
         output=Path('build/projection-join-data'), grades=Path('research/transfer/entrance-relief/projection-spectral-grade.json')):
    output.mkdir(exist_ok=True)
    m=json.loads((baseline/'manifest.json').read_bytes());rows=[]
    for r in json.loads(grades.read_bytes()):
        if not r['installed']:continue
        tile=next(t for t in m['tiles'] if t['id']==r['owner'])
        off=np.array(m['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        sc=trimesh.load_scene(baseline/tile['glb'],process=False)
        hs=[]
        for n in sc.graph.nodes_geometry:
            if '_'+r['id']+'_' in n and n.endswith('_building'):
                tr,k=sc.graph[n];mesh=sc.geometry[k].copy();mesh.apply_transform(tr);hs.append(mesh)
        p=np.load(cache/(r['id']+'-'+FLIGHTS[0]+'.npz'))['points']
        src=np.load(cache/(r['key']+'.npz'))
        joined=connect(src,trimesh.util.concatenate(hs),off,p)
        if joined:
            v,f,stats=joined
        else:
            v,f,stats=src['vertices'],src['faces'],dict(added_strips=0,added_plan_area_m2=0)
        np.savez_compressed(output/(r['key']+'.npz'),vertices=v,faces=f)
        for flight in FLIGHTS:
            link=output/(r['id']+'-'+flight+'.npz')
            if not link.exists():link.symlink_to((cache/link.name).resolve())
        rows.append(dict(**r,join=stats))
    return rows


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
