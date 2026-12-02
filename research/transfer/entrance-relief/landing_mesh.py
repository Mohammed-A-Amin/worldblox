"""Bend the existing brick solid onto a measured landing while keeping a continuous approach."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import trimesh
from shapely import STRtree, union_all
from shapely.geometry import Point, Polygon

from worldblox import build
from worldblox.grid import Grid
from worldblox.mapdata import build_scenery, door_approaches, load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces


def refine(mesh, center, economical):
    vertices=mesh.vertices.copy()
    faces=mesh.faces.copy()
    for _ in range(7):
        edges=faces[:,[0,1,1,2,2,0]].reshape(-1,2)
        edges,lookup=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True)
        xy=vertices[edges][:,:,[0,2]]
        low,high=xy.min(axis=1),xy.max(axis=1)
        near=np.all((high>=center-3.6)&(low<=center+3.6),axis=1)
        chosen=near & (np.linalg.norm(xy[:,1]-xy[:,0],axis=1)>(.5 if economical else .32))
        if not chosen.any():break
        ids=np.full(len(edges),-1)
        ids[chosen]=len(vertices)+np.arange(chosen.sum())
        mid=vertices[edges[chosen]].mean(axis=1)
        mids=ids[lookup].reshape(-1,3)
        cut=(mids>=0).any(axis=1)
        fresh=[]
        # Use shared midpoint indices on both sides of every divided edge.
        centers=[]
        for j,(face,split) in enumerate(zip(faces[cut],mids[cut],strict=True)):
            if economical:
                count=(split>=0).sum()
                if count==3:
                    a,b,c=face
                    ab,bc,ca=split
                    fresh.extend([(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)])
                else:
                    start=np.flatnonzero(split>=0 if count==1 else split<0)[0]
                    a,b,c=np.roll(face,-start)
                    ab,bc,ca=np.roll(split,-start)
                    if count==1:
                        fresh.extend([(a,ab,c),(ab,b,c)])
                    else:
                        fresh.extend([(a,b,bc),(a,bc,ca),(bc,c,ca)])
                continue
            ring=[]
            for a,b in zip(face,split,strict=True):
                ring.append(a)
                if b>=0:ring.append(b)
            centers.append(vertices[face].mean(axis=0))
            pivot=len(vertices)+len(mid)+j
            fresh.extend((a,b,pivot) for a,b in zip(ring,ring[1:]+ring[:1],strict=True))
        vertices=np.vstack((vertices,mid,np.array(centers).reshape(-1,3)))
        faces=np.vstack((faces[~cut],fresh))
    return trimesh.Trimesh(vertices=vertices,faces=faces,process=False)


def run(output,economical=False,transfer=False,connect=False):
    if output.exists():raise FileExistsError(output)
    grid=Grid()
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    features,scenery,source=load_map(grid,Path('.cache/osm'),building_passages=False)
    scenery.low_relief_paving=True
    door=next(d for ds in scenery.entrances.values() for d in ds if d.node==12632518271)
    # Fixed fit trained without strip 603; leave its returns unused by the mesh.
    fits=json.loads(Path(__file__).with_name('wheeler-landing.json').read_bytes())
    plane=next(f['fit'] for f in fits if f['train']==[604.,611.,612.])
    sites=[(door,'brick',plane)]
    if transfer:
        records=json.loads(Path(__file__).with_name('landing-clearance.json').read_bytes())
        lookup={d.node:d for ds in scenery.entrances.values() for d in ds}
        sites.extend((lookup[r['node']],r['material'],r['fit']) for r in records)
    joins=[]
    if connect:
        for d,material,_ in sites:
            # Extend only to a single pedestrian surface already spanning the full jamb width.
            left,right=d.origin+np.array([[-.5],[.5]])*d.width*d.axis
            face=[Point(left+.08*d.normal),Point(right+.08*d.normal)]
            nearby=[scenery.features[i] for i in scenery.index.query(Point(d.origin).buffer(1),predicate='intersects')]
            if any(any(f.geometry.covers(p) for p in face) for f in nearby if f.kind in ('road','steps')):continue
            candidates=[f for f in nearby if f.material==material and f.kind=='road' and f.tags.get('highway')=='footway']
            if len(candidates)!=1:continue
            walk=candidates[0]
            for depth in np.arange(.1,1.01,.05):
                outer=[left+depth*d.normal,right+depth*d.normal]
                if not all(walk.geometry.covers(Point(pt)) for pt in outer):continue
                apron=Polygon([left,right,outer[1],outer[0]])
                added=apron.difference(walk.geometry).area
                walk.geometry=union_all([walk.geometry,apron],grid_size=.000001)
                joins.append(dict(node=d.node,way=walk.id,inferred_area_m2=added,join_depth_m=depth))
                break
        indexed=scenery.index.geometries.copy()
        changed={r['way'] for r in joins}
        for i,feature in enumerate(scenery.features):
            if feature.id in changed:indexed[i]=feature.geometry
        scenery.index=STRtree(indexed)
    def approaches(scene,grades,survey):
        paths=door_approaches(scene,grades,survey)
        for d,_,model in sites:
            grades[d.node]=model['sill_m']
        return paths
    def scenery_meshes(scene,tile,survey,heights):
        items=build_scenery(scene,tile,survey,heights)
        local=[site for site in sites if tile.covers(Point(site[0].origin))]
        if not local:return items
        terrain=TerrainFaces(tile.bounds,heights)
        result=[]
        for mat,mesh in items:
            for d,material,model in local:
                if mat!=material:continue
                mesh=refine(mesh,d.origin,economical)
                xy=mesh.vertices[:,[0,2]]
                dx=(xy-d.origin)@d.axis
                dz=(xy-d.origin)@d.normal
                # Keep the surveyed rectangle. Blend out to the unchanged walkway over one metre.
                distance=np.maximum.reduce([abs(dx)-d.width/2-.25,-dz-.1,dz-1.55])
                w=np.clip(1.-distance,0,1)
                take=w>0
                w=w[take];w=w*w*(3-2*w)
                target=model['sill_m']+dx[take]*model['side_slope']+(dz[take]-.08)*model['out_slope']
                delta=target-(terrain.height(xy[take])+.028)
                mesh.vertices[take,1]+=w*delta
            result.append((mat,mesh))
        return result
    policy=read_program(json.loads(Path('worldblox/data/policies/roof-v1.json').read_bytes()))
    with patch.object(build,'door_approaches',approaches),patch.object(build,'build_scenery',scenery_meshes):
        build.compile_region(grid,survey,features,scenery,source,output,policy,registered_facades=True)
    (output/'landing-joins.json').write_text(json.dumps(joins,indent=2))
    cameras=json.loads(Path('build/berkeley-door-paving-view/cameras.json').read_bytes())
    views=[cameras[1]]
    origin=np.array(json.loads((output/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
    for d,_,model in sites[1:]:
        target=np.array([d.origin[0],model['sill_m']+.6,d.origin[1]])-origin
        eye=target+[3*d.normal[0]+.65*d.axis[0],.95,3*d.normal[1]+.65*d.axis[1]]
        views.append(dict(eye=eye.tolist(),target=target.tolist()))
    (output/'cameras.json').write_text(json.dumps(views))


if __name__=='__main__':
    run(Path(sys.argv[1]),economical="--economical" in sys.argv[2:],transfer="--transfer" in sys.argv[2:],connect="--connect" in sys.argv[2:])
