"""Replace eligible grandstand shell sections with observed seating tiers in a campus preview."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity, union_all, contains_xy
from shapely.geometry import box

from returns_fit import extract
from tier_fit import regions, tread_plane, promote, bank
from worldblox.campus_building_grade import feature_nodes, _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def prism(polygon,base,top):
    solid=trimesh.creation.extrude_polygon(polygon,top-base)
    x,z,y=solid.vertices.T
    solid.vertices=np.column_stack((x,y+base,z))
    solid.invert()
    return solid


def run(folder,out,surveys,tilt=False,gate=False,spatial=False,banks=False):
    manifest=json.loads((folder/'manifest.json').read_bytes())
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    grid=Grid(manifest['bounds_wsen'])
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    owners=feature_nodes(scene,manifest['features'],None)
    grade={};cameras=[];checks=[]
    for fid,poly,t in buildings:
        if not grid.polygon.covers(poly) or not (t.get('building')=='grandstand' or t.get('leisure')=='bleachers'):
            continue
        nodes=[n for n in owners[fid] if n.endswith('_building')]
        if len(nodes)!=1:
            continue
        n=nodes[0]
        prior=_world_mesh(scene,[n],origin)
        prior.merge_vertices()
        q=np.array(poly.minimum_rotated_rectangle.exterior.coords)
        edges=np.diff(q,axis=0);axis=edges[np.linalg.norm(edges,axis=1).argmax()].copy()
        axis/=np.linalg.norm(axis);B=np.column_stack((axis,[-axis[1],axis[0]]))
        center=np.array(poly.centroid.coords[0])
        local=affinity.affine_transform(poly,[*B[:,0],*B[:,1],*(-center@B)]).buffer(-.1)
        cloud=extract(grid,poly,surveys[0],classes=(0,1,2,6,8),point_source_ids=True)
        aligned=(cloud[:,:2]-center)@B
        ref=extract(grid,poly,surveys[1],classes=(0,1,2,6,8))
        ref=ref[ref[:,3]==ref[:,4]]
        uv=(ref[:,:2]-center)@B
        old=prior.copy();old.vertices[:,[0,2]]=(old.vertices[:,[0,2]]-center)@B
        blocks=[]; solids=[];pred=[];refs=[];poses=[]
        retained=[];bank_count=0
        for i,j,(width,phase,rise,base) in regions(aligned,cloud):
            u=i*8; v=j*5
            footprint=box(u,v,u+8,v+5).intersection(local)
            if footprint.geom_type!='Polygon' or footprint.area<35:
                continue
            bank_model=None
            if gate:
                subset=(aligned[:,0]>=u)&(aligned[:,0]<u+8)&(aligned[:,1]>=v)&(aligned[:,1]<v+5)&(cloud[:,3]==cloud[:,4])
                old_h=mesh_heights(prior,cloud[subset,:2])
                if not promote(cloud[subset],aligned[subset],old_h,u,v,spatial):
                    if banks:
                        bank_model=bank(cloud[subset],aligned[subset],old_h,u,v)
                    if bank_model is None:
                        held=ref[contains_xy(footprint,uv[:,0],uv[:,1])]
                        retained.append(held)
                        continue
                    bank_count+=1
            plane=np.zeros(3)
            if tilt:
                selected=(aligned[:,0]>=u)&(aligned[:,0]<u+8)&(aligned[:,1]>=v)&(aligned[:,1]<v+5)&(cloud[:,3]==cloud[:,4])
                plane=tread_plane(aligned[selected],cloud[selected,2],u,v,(width,phase,rise,base))
            cuts=np.unique(np.r_[0,np.arange(phase,5,width),5])
            if bank_model is not None:cuts=[0,5]
            for left,right in zip(cuts[:-1],cuts[1:]):
                cell=box(u,v+left,u+8,v+right).intersection(footprint)
                if cell.geom_type!='Polygon' or cell.area<.00001:continue
                y=base+rise*np.floor(((right+left)/2-phase)/width)
                slab=prism(cell,min(prior.bounds[0,1],y)-.25,y)
                top=abs(slab.vertices[:,1]-y)<1e-6
                x,z=slab.vertices[top][:,[0,2]].T
                level=np.floor(((right+left)/2-phase)/width)
                slab.vertices[top,1]+=plane[0]*(x-u-4)+plane[1]*((z-v-phase)/width-level-.5)+plane[2]
                if bank_model is not None:
                    slab.vertices[top,1]=bank_model[0]*(x-u-4)+bank_model[1]*(z-v-2.5)+bank_model[2]
                solids.append(slab)
            blocks.append(footprint)
            mask=contains_xy(footprint,uv[:,0],uv[:,1])
            refs.append(ref[mask]);pred.extend(base+rise*((uv[mask,1]-v-phase)/width-.5))
            poses.append((u+4,v+2.5,base+rise*np.floor((2.5-phase)/width),np.sign(rise)))
        if not blocks:
            grade[fid]=dict(blocks=0,retained=len(retained))
            if retained:
                olds=np.concatenate(retained)
                z=mesh_heights(prior,olds[:,:2])
                grade[fid].update(all_scored=int(np.isfinite(z).sum()),all_mae_m=float(np.nanmean(abs(z-olds[:,2]))))
            continue
        footprint=union_all(blocks)
        cuts=[prism(p,prior.bounds[0,1]-3,prior.bounds[1,1]+3) for p in getattr(footprint,'geoms',[footprint])]
        rest=trimesh.boolean.difference([old,*cuts],engine='manifold')
        fitted=trimesh.boolean.union([rest,*solids],engine='manifold')
        fitted.vertices[:,[0,2]]=fitted.vertices[:,[0,2]]@B.T+center
        fitted.vertices-=origin
        fitted.visual.face_colors=[176,168,155,255]
        name=fid+'_tier_trial'
        scene.delete_geometry(scene.graph[n][1])
        scene.add_geometry(fitted,node_name=name,geom_name=name)
        ref=np.concatenate(refs);checks.append((fid,name,ref,np.asarray(pred),prior,retained))
        grade[fid]=dict(blocks=len(blocks),banks=bank_count,area_m2=float(footprint.area),faces=len(fitted.faces),volume=bool(fitted.is_volume))
        u,v,y,sign=poses[len(poses)//2]
        def pos(du,dv,h):
            xy=center+B@np.array([u+du,v+dv])
            return (np.r_[xy[0],h,xy[1]]-origin).tolist()
        cameras.append(dict(eye=pos(-2,-sign*2,y+1.55),target=pos(2,sign*2,y+.5),feature=fid))
    scene.export(out/'campus.glb')
    reload=trimesh.load_scene(out/'campus.glb',process=False)
    for fid,name,ref,pred,prior,retained in checks:
        loaded=_world_mesh(reload,[name],origin)
        new=mesh_heights(loaded,ref[:,:2]);before=mesh_heights(prior,ref[:,:2]);valid=np.isfinite(new)&np.isfinite(before)
        def errors(h):
            delta=abs(h[valid]-ref[valid,2]);return dict(median_m=float(np.median(delta)),mae_m=float(delta.mean()),within_10cm=float(np.mean(delta<=.10)))
        grade[fid].update(older_returns=len(ref),scored=int(valid.sum()),campus=errors(before),slope=errors(pred),tiers=errors(new))
        if gate:
            all_ref=np.concatenate([ref,*retained])
            z=mesh_heights(loaded,all_ref[:,:2])
            old_z=mesh_heights(prior,all_ref[:,:2])
            ok=np.isfinite(z)&np.isfinite(old_z)
            grade[fid].update(retained=len(retained),all_scored=int(ok.sum()),all_mae_m=float(abs(z[ok]-all_ref[ok,2]).mean()),
                original_all_mae_m=float(abs(old_z[ok]-all_ref[ok,2]).mean()))
    (out/'cameras.json').write_text(json.dumps(cameras)+'\n')
    return grade


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('campus','out','grade'):p.add_argument(key,type=Path)
    p.add_argument('surveys',nargs=2)
    p.add_argument("--tilt",action="store_true")
    p.add_argument("--gate",action="store_true")
    p.add_argument("--spatial",action="store_true")
    p.add_argument("--banks",action="store_true")
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    a.grade.write_text(json.dumps(run(a.campus,a.out,a.surveys,a.tilt,a.gate,a.spatial,a.banks),indent=2)+'\n')
