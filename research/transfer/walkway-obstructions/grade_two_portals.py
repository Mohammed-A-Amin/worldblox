"""Grade continuous walking support from the exterior, into and through the final host mesh."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString

from covered_route_portals import route
from two_portal_passage import fit
from worldblox.campus_building_grade import _world_mesh


def grade(folder,record,eye_height=1.45,reference_profile=None):
    report=json.loads(record.read_bytes())
    if reference_profile:
        reference=json.loads(reference_profile.read_bytes())
        def elevation(station):return np.interp(station,reference['station_m'],reference['endpoint_m'])
    else:
        ref=fit(report)['floor_m']
        def elevation(station):return np.full_like(station,ref,dtype=float)
    _,feature,host=route(report['way'],report['building'])
    line=LineString(report['connected_centerline']) if 'connected_centerline' in report else feature.centerline
    stations=np.arange(.05,line.length,.18)
    def xy(s):return shapely.get_coordinates(shapely.line_interpolate_point(line,s))
    centers=xy(stations);directions=xy(stations+.03)-xy(stations-.03)
    normals=directions[:,::-1]*[-1,1]/np.linalg.norm(directions,axis=1)[:,None]
    points=np.vstack([centers+n*normals for n in (-.42,0,.42)])
    eyes=np.column_stack((points[:,0],np.tile(elevation(stations),3)+eye_height,points[:,1]))
    down=np.tile([0,-1.,0],(len(points),1))
    m=json.loads((folder/'manifest.json').read_bytes());origin=np.asarray(m['assembled_origin_east_up_south_m'])
    sc=trimesh.load_scene(folder/'campus.glb',process=False)
    floor=np.full(len(eyes),np.nan)
    support_node=np.full(len(eyes),'',dtype=object)
    candidates={}
    for n in sc.graph.nodes_geometry:
        ishost=('_'+report['building']+'_') in n and n.endswith('_building')
        if not (n.endswith('_building') or n.endswith('_ground') or n.rsplit('_',2)[-2] in {'asphalt','concrete','pavers','gravel','brick','stone'}):continue
        tf,k=sc.graph[n];bounds=sc.geometry[k].bounds+tf[:3,3]+origin
        if np.any(points.min(axis=0)>bounds[1,[0,2]]) or np.any(points.max(axis=0)<bounds[0,[0,2]]):continue
        mesh=_world_mesh(sc,[n],origin)
        hits,ids,_=mesh.ray.intersects_location(eyes,down,multiple_hits=False)
        if len(ids):
            heights=np.full(len(eyes),np.nan)
            heights[ids]=hits[:,1]
            candidates[n]=heights
            higher=~np.isfinite(floor[ids]) | (hits[:,1]>floor[ids])
            support_node[ids[higher]]=n
            floor[ids]=np.fmax(floor[ids],hits[:,1])
        if ishost:shell=mesh
    if not np.isfinite(floor).all():raise ValueError('Missing walking support')
    ground=eyes.copy();ground[:,1]=floor
    overhead,roof_ids,_=shell.ray.intersects_location(ground+[0,.05,0],-down,multiple_hits=False)
    clearance=overhead[:,1]-floor[roof_ids] if len(roof_ids) else np.array([])
    body=np.vstack([ground+[0,h,0] for h in (.35,1.10,1.65)])
    overlaps={}
    for n in sc.graph.nodes_geometry:
        tf,k=sc.graph[n]
        bounds=sc.geometry[k].bounds+tf[:3,3]+origin
        mask=((body>=bounds[0])&(body<=bounds[1])).all(axis=1)
        if not mask.any():
            continue
        mesh=_world_mesh(sc,[n],origin)
        ids=np.flatnonzero(mask)[mesh.contains(body[mask])]
        if len(ids):
            station=stations[ids%len(stations)]
            overlaps[n]=dict(hits=len(ids),first_m=float(station.min()),last_m=float(station.max()))
    cases=[int(shell.contains(ground+[0,h,0]).sum()) for h in (.35,1.10,1.65)]
    diffs=abs(np.diff(floor.reshape(3,-1),axis=1))
    lane,ix=np.unravel_index(diffs.argmax(),diffs.shape)
    def contact(i):
        idx=lane*len(stations)+i
        return dict(station_m=float(stations[i]),lane_offset_m=(-.42,0,.42)[lane],
                    support=support_node[idx],surfaces_m={n:float(z[idx]) for n,z in candidates.items() if np.isfinite(z[idx])})
    center=floor.reshape(3,-1)[1]
    # Qualify older route stations with a low horizontal patch near the training elevation.
    # Compare against exactly the same stations for all candidate meshes.
    held=list(report['flights'].values())[1]
    cells=[(s,min(bands,key=lambda b:abs(b['z_m']-z))['z_m']) for s,z,bands in zip(report['station_m'],elevation(report['station_m']),held) if bands and min(abs(b['z_m']-z) for b in bands)<.4]
    x,z=np.array(cells).T
    err=abs(np.interp(x,stations,center)-z)
    return dict(all_mesh_body_overlaps=overlaps,worst_contacts=[contact(ix),contact(ix+1)],samples=len(eyes),body_hits=cases,overhead_samples=len(clearance),min_headroom_m=float(clearance.min()) if len(clearance) else None,under_2m=int(sum(clearance<2.)),low_ceiling=[dict(lane=int(j//len(stations)),station_m=round(float(stations[j%len(stations)]),2),clearance_m=round(float(c),3)) for j,c in zip(roof_ids,clearance) if c<2.],worst_adjacent_m=float(diffs.max()),worst_pair_m=stations[ix:ix+2].tolist(),
                low_support=[dict(lane=int(l),station_m=round(float(stations[i]),2),height_m=round(float(floor.reshape(3,-1)[l,i]),3)) for l,i in np.argwhere(floor.reshape(3,-1)<elevation(stations)-.5)],
                older_stations=len(z),older_station_mae_m=float(err.mean()),within_25cm=int(sum(err<.25)),
                stations_m=stations.round(3).tolist(),center_floor_m=center.round(3).tolist())


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('record',type=Path)
    p.add_argument('--reference-profile',type=Path)
    p.add_argument('--eye-height',type=float,default=1.45)
    print(json.dumps(grade(**vars(p.parse_args())),indent=2))
