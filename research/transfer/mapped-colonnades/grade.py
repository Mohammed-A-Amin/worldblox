"""Measure the open route, pier surfaces, ceiling, and contrasting older survey returns."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import LineString
from returns_fit import extract
from worldblox.grid import Grid
from worldblox.campus_building_grade import _world_mesh, feature_nodes


def read(path):
    return json.loads(path.read_bytes())


def stats(mesh,xyz):
    if not len(xyz):
        return None
    _,dist,_=mesh.nearest.on_surface(xyz)
    return dict(count=len(xyz), mean_m=float(dist.mean()),p90_m=float(np.quantile(dist,.9)))


def grade(base,trial):
    m=read(trial/'manifest.json');g=Grid(m['bounds_wsen'])
    profiles=[(f,p['mapped_colonnade']) for f in m['features'] for p in f['pieces'] if 'mapped_colonnade' in p]
    f,r=profiles[0]
    a=np.array(r['start']);b=np.array(r['basis']);floor=r['floor_m'];top=r['soffit_m']
    def xyz(u,v,h):
        u,v,h=np.broadcast_arrays(u,v,h);xy=a+np.column_stack((u,v))@b.T
        return np.column_stack((xy[:,0],h,xy[:,1]))
    origin=np.array(m['assembled_origin_east_up_south_m'])
    compare={}
    stations=np.arange(.5,r['length_m'],.5)
    piers=np.array(r['piers']);centers=(piers[:,0]+piers[:,1])/2
    test=np.concatenate([xyz(stations,offset,floor+1.6) for offset in [-.35,0,.35]])
    pier_test=xyz(centers,(piers[:,2]+piers[:,3])/2,floor+2)
    openings=xyz((centers[1:]+centers[:-1])/2,r['edge_m']-.25,floor+2)
    line=LineString([a,a+r['length_m']*b[:,0]])
    source='USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'
    pts=extract(g,line.buffer(4),source,classes=(0,1,6))
    ground_ref=extract(g,line.buffer(4),source,classes=(2,))
    gr_uv=(ground_ref[:,:2]-a)@b
    lip=(gr_uv[:,0]>0)&(gr_uv[:,0]<r['length_m'])&(abs(gr_uv[:,1]-r['edge_m'])<.8)
    ground_ref=ground_ref[lip]; gr_uv=gr_uv[lip]
    uv=(pts[:,:2]-a)@b
    along=(uv[:,0]>0)&(uv[:,0]<r['length_m'])
    front=along&(uv[:,1]>.2)&(uv[:,1]<r['edge_m']+.5)
    shaft=front&(pts[:,2]>floor+1)&(pts[:,2]<top-.5)
    near_floor=front&(abs(pts[:,2]-floor)<.4)
    pier_reference_counts=[int((shaft & (uv[:,0]>=lo-.15) & (uv[:,0]<=hi+.15)).sum())
                           for lo,hi,_,_ in piers]
    ends=xyz(np.array([-.05,r["length_m"]+.05]),0,floor)
    heights=[]
    for folder in [base,trial]:
        scene=trimesh.load_scene(folder/'campus.glb',process=False)
        names=feature_nodes(scene,read(folder/'manifest.json')['features'],None)
        shell=_world_mesh(scene,[n for n in names[f['id']] if n.endswith('_building')],origin)
        route_heights=np.full(2,np.nan)
        from worldblox.experiment import mesh_heights
        xy=ends[:,[0,2]]
        for n in scene.graph.nodes_geometry:
            if n.rsplit("_",2)[-2] not in {"concrete","pavers","brick","gravel","asphalt"} and not n.endswith("_ground"):
                continue
            surface=_world_mesh(scene,[n],origin)
            lo,hi=surface.bounds[:,[0,2]]
            if ((xy>=lo)&(xy<=hi)).all(axis=1).any():
                route_heights=np.fmax(route_heights,mesh_heights(surface,xy))
        views=shell.contains(test)
        roofprobe=xyz(stations,0,shell.bounds[1,1]+2)
        hits,idx,_=shell.ray.intersects_location(roofprobe,np.tile([0,-1,0],(len(stations),1)),multiple_hits=False)
        ordered=np.full(len(stations),np.nan);ordered[idx]=hits[:,1];heights.append(ordered)
        feet=xyz(stations,0,floor+1.6)
        paving=[]
        for vector in ([0,-1,0],[0,1,0]):
            hits,ids,_=shell.ray.intersects_location(feet,np.tile(vector,(len(feet),1)),multiple_hits=False)
            paving.append(dict(hits=len(ids),median_y=float(np.median(hits[:,1])) if len(ids) else None))
        inside_ends=xyz([.05,r["length_m"]-.05],0,floor+1.5)
        under,ii,_=shell.ray.intersects_location(inside_ends,np.tile([0,-1.,0],(2,1)),multiple_hits=False)
        sill=np.full(2,np.nan);sill[ii]=under[:,1]
        ref_locations=xyz(gr_uv[:,0],0,floor+1.6)
        if len(ref_locations):
            hits,ids,_=shell.ray.intersects_location(ref_locations,np.tile([0,-1.,0],(len(ref_locations),1)),multiple_hits=False)
            errors=abs(ground_ref[ids,2]-hits[:,1])
        else:
            errors=np.array([])
        compare[folder.name]=dict(older_ground_lip_points=len(errors),projected_floor_mae_m=float(np.mean(errors)) if len(errors) else None,
            end_floor_elevations_m=sill.tolist(),walking_probes=len(test),occupied=int(views.sum()),
            solid_piers=int(shell.contains(pier_test).sum()),between_pier_open=int((~shell.contains(openings)).sum()),
            shaft_reference=stats(shell,pts[shaft][:,[0,2,1]]),floor_band_reference=stats(shell,pts[near_floor][:,[0,2,1]]),
            floor_ceiling=paving, approach_minus_gallery_floor_m=(route_heights-sill).tolist())
    cameras=[]
    for eye,tgt in [((2,0,floor+1.65),(24,0,floor+2)),((31,11,floor+1.65),(31,0,floor+3.5))]:
        cameras.append(dict(eye=(xyz(*eye)[0]-origin).tolist(),target=(xyz(*tgt)[0]-origin).tolist()))
    (trial/'cameras.json').write_text(json.dumps(cameras)+'\n')
    assert np.isfinite(heights).all()
    return dict(pier_reference_counts=pier_reference_counts,way=r['way'],building=f['name'],piers=len(piers),bays=len(openings),ref=source,
                max_roof_change_m=float(np.max(np.abs(heights[1]-heights[0]))),comparisons=compare)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','trial','output'):p.add_argument(k,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(grade(a.base,a.trial),indent=2)+'\n')
