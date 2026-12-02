"""Score curved seating shells reconstructed from radial laser profiles."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity, contains_xy, union_all
from shapely.geometry import Polygon

from radial import arc
from returns_fit import extract
from tier_fit import profile, tread_plane
from trial import prism
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def wedge(r0,r1,angles):
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    return Polygon(np.round(np.concatenate((unit*r1,unit[::-1]*r0)),7))


def polar(cloud,center):
    delta=cloud[:,:2]-center
    return np.linalg.norm(delta,axis=1),np.arctan2(delta[:,1],delta[:,0])


def run(source,out,surveys,tilt=False):
    m=json.loads((source/'manifest.json').read_bytes())
    origin=np.array(m['assembled_origin_east_up_south_m'])
    grid=Grid(m['bounds_wsen']);buildings,_,_=load_map(grid,Path('.cache/osm'))
    base=trimesh.load_scene(source/'campus.glb',process=False)
    owners=feature_nodes(base,m['features'],None)
    grades={};probes=[];cameras=[];sectors=[]
    for fid,poly,t in buildings:
        if not grid.polygon.covers(poly) or poly.area<500 or (t.get('building') not in ('stadium','grandstand','theatre') and t.get('leisure')!='bleachers'):continue
        fit=arc(poly)
        if fit is None:
            grades[fid]=dict(blocks=0,reason='no supported footprint arc')
            continue
        center,radius=fit
        local=affinity.translate(poly,-center[0],-center[1]).buffer(-.15)
        node,=[n for n in owners[fid] if n.endswith('_building')]
        shell=_world_mesh(base,[node],origin);shell.merge_vertices()
        old=shell.copy();old.apply_translation([-center[0],0,-center[1]])
        primary,ref=[extract(grid,poly,name,classes=(0,1,2,6,8)) for name in surveys]
        primary=primary[primary[:,3]==primary[:,4]];ref=ref[ref[:,3]==ref[:,4]]
        r,theta=polar(primary,center);rr,tt=polar(ref,center)
        angular_width=np.pi/15
        gi=np.floor((theta+np.pi)/angular_width).astype(int)
        gj=np.floor(r/5).astype(int)
        labels=gi*1000+gj
        order=np.argsort(labels);groups=np.split(order,1+np.flatnonzero(np.diff(labels[order])))
        blocks=[];solids=[];checks=[];smooth=[];view=[]
        for ids in groups:
            if len(ids)<500:continue
            i,j=gi[ids[0]],gj[ids[0]]
            if j<1 or 5*j>radius:continue
            ang=-np.pi+angular_width*(i+np.linspace(0,1,5))
            footprint=wedge(j*5,j*5+5,ang).intersection(local)
            if footprint.geom_type!='Polygon' or footprint.area<wedge(j*5,j*5+5,ang).area*.90:continue
            # Both halves of the arc must contribute to the apparent rows.
            half=theta[ids]>ang.mean()
            models=[profile(r[ids][take]-j*5,primary[ids,2][take]) for take in [half,~half]]
            if any(q is None for q in models):continue
            if abs(models[0][0]-models[1][0])>.12:continue
            p=profile(r[ids]-j*5,primary[ids,2])
            if p is None:continue
            width,phase,rise,height=p
            # Express angular distance as metres of arc about this section midpoint.
            midradius=j*5+2.5
            center_angle=ang.mean()
            tilt_model=np.zeros(3)
            if tilt:
                coordinates=np.column_stack(((theta[ids]-center_angle)*midradius+4,r[ids]-j*5))
                tilt_model=tread_plane(coordinates,primary[ids,2],0,0,p)
            cuts=np.unique(np.r_[0,np.arange(phase,5,width),5])+j*5
            for lo,hi in zip(cuts[:-1],cuts[1:]):
                piece=wedge(lo,hi,ang).intersection(footprint)
                if piece.geom_type!='Polygon' or piece.area<.0001:continue
                z=height+rise*np.floor(((hi+lo)/2-j*5-phase)/width)
                slab=prism(piece,min(z,old.bounds[0,1])-.25,z)
                top=abs(slab.vertices[:,1]-z)<1e-6
                xy=slab.vertices[top][:,[0,2]]
                along=np.angle(np.exp(1j*(np.arctan2(xy[:,1],xy[:,0])-center_angle)))*midradius
                level=np.floor(((hi+lo)/2-j*5-phase)/width)
                fraction=(np.linalg.norm(xy,axis=1)-j*5-phase)/width-level-.5
                slab.vertices[top,1]+=tilt_model[0]*along+tilt_model[1]*fraction+tilt_model[2]
                solids.append(slab)
            sectors.append(dict(feature=fid,ring=int(j),sector=int(i),polygon=affinity.translate(footprint,*center).__geo_interface__))
            blocks.append(footprint)
            idx=contains_xy(footprint,ref[:,0]-center[0],ref[:,1]-center[1])
            checks.append(ref[idx]);smooth.extend(height+rise*((rr[idx]-j*5-phase)/width-.5))
            view.append((ang.mean(),j*5+2.5,height+rise*np.floor((2.5-phase)/width),np.sign(rise)))
        grades[fid]=dict(blocks=len(blocks),arc_radius_m=radius,center=center.tolist())
        if not blocks:continue
        region=union_all(blocks)
        cutters=[prism(p,old.bounds[0,1]-3,old.bounds[1,1]+3) for p in getattr(region,'geoms',[region])]
        rest=trimesh.boolean.difference([old,*cutters],engine='manifold')
        new=trimesh.boolean.union([rest,*solids],engine='manifold')
        new.apply_translation([center[0]-origin[0],-origin[1],center[1]-origin[2]])
        new.visual.face_colors=[173,167,151,255];name=fid+'_tier_trial'
        base.delete_geometry(base.graph[node][1]);base.add_geometry(new,node_name=name,geom_name=name)
        grades[fid].update(area_m2=region.area,faces=len(new.faces),volume=bool(new.is_volume))
        probes.append((fid,name,shell,np.concatenate(checks),np.asarray(smooth)))
        angle,rad,z,sign=view[len(view)//2]
        def pos(offset,turn,h):
            pt=center+(rad+offset)*np.array([np.cos(angle+turn),np.sin(angle+turn)])
            return (np.r_[pt[0],h,pt[1]]-origin).tolist()
        cameras.append(dict(feature=fid,eye=pos(-sign*2,-.09,z+1.55),target=pos(sign*2,.09,z+.6)))
    base.export(out/'campus.glb');scene=trimesh.load_scene(out/'campus.glb',process=False)
    for fid,name,shell,ref,smooth in probes:
        prior=mesh_heights(shell,ref[:,:2]);new=mesh_heights(_world_mesh(scene,[name],origin),ref[:,:2])
        good=np.isfinite(prior)&np.isfinite(new)
        grades[fid].update(older_points=len(ref),scored=int(good.sum()))
        for key,h in [('previous',prior),('rake',smooth),('tiers',new)]:
            err=abs(h[good]-ref[good,2])
            grades[fid][key]=dict(mae_m=float(err.mean()),median_m=float(np.median(err)))
    (out/'seating-sectors.json').write_text(json.dumps(sectors)+'\n')
    (out/'cameras.json').write_text(json.dumps(cameras)+'\n')
    return grades


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out','grade'):p.add_argument(k,type=Path)
    p.add_argument('surveys',nargs=2)
    p.add_argument("--tilt",action="store_true")
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    a.grade.write_text(json.dumps(run(a.source,a.out,a.surveys,a.tilt),indent=2)+'\n')
