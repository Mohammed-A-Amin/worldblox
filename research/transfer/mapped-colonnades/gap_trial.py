"""Test a short connector against the exported gallery floor and measured landing."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def masked_paths(trace, span):
    results=[]
    for end in trace:
        for way in sorted({r['way'] for r in end['samples'] if r['kind']=='road'}):
            rows=[r for r in end['samples'] if r['way']==way]
            next_start=-1.
            for i,left in enumerate(rows):
                start=left['station_m']
                if start<next_start:
                    continue
                later=[r for r in rows[i+1:] if span<=r['station_m']-start<span+.6]
                if not later:
                    continue
                right=later[0]
                primary,older=[k for k in left if isinstance(left[k],dict)]
                if min(left[primary]['count'],right[primary]['count'])<12:
                    continue
                length=right['station_m']-start
                # Keep reference neighborhoods away from both endpoint sampling disks.
                inside=[r for r in rows[i+1:] if .72<r['station_m']-start<length-.72 and r[older]['count']>=2]
                if not inside:
                    continue
                heights=[left[primary]['median_m'],right[primary]['median_m']]
                s=np.array([r['station_m']-start for r in inside])
                z=np.array([r[older]['median_m'] for r in inside])
                line=np.interp(s,[0,length],heights)
                results.append(dict(way=way,start_m=start,length_m=length,probes=len(z),
                    grade=abs(heights[1]-heights[0])/length,raw_mae_m=float(abs(line-z).mean()),
                    level_mae_m=float(abs(np.mean(heights)-z).mean())))
                next_start=right['station_m']+.001
    return results


def trial(campus, landing, trace, output):
    m=json.loads((campus/'manifest.json').read_bytes()); origin=np.array(m['assembled_origin_east_up_south_m'])
    grid=Grid(m['bounds_wsen'])
    _,scenery,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    sources={f.id:f for f in scenery.features}
    scene=trimesh.load_scene(campus/'campus.glb',process=False)
    owners=feature_nodes(scene,m['features'],None)
    surface=trimesh.load_mesh(landing,process=False)
    surface.apply_translation(origin)
    results={}
    for host in m['features']:
        for piece in host['pieces']:
            gallery=piece.get('mapped_colonnade')
            if not gallery:
                continue
            shell=_world_mesh(scene,[n for n in owners[host['id']] if n.endswith('_building')],origin)
            route=sources[gallery['way']].centerline
            for f in sources.values():
                if f.kind!='road' or f.tags.get('highway')!='footway' or f.centerline is None or len(f.centerline.coords)!=2 or f.centerline.length>10:
                    continue
                ends=np.array(f.centerline.coords)
                shared=np.linalg.norm(ends[:,None]-np.array([route.coords[0],route.coords[-1]])[None,:],axis=2)
                if shared.min()>.01:
                    continue
                if shared.argmin()//2:
                    ends=ends[::-1]
                start,end=ends
                length=f.centerline.length; axis=(end-start)/length; side=axis[::-1]*[-1,1]
                offsets=np.linspace(-.48,.48,7)*f.geometry.area/length
                stations=np.arange(.025,length,.05)
                xy=start+stations[:,None,None]*axis+offsets[None,:,None]*side
                measured=mesh_heights(surface,xy.reshape(-1,2)).reshape(xy.shape[:2])
                if not np.isfinite(measured).any():
                    continue
                hits_start=start-.05*axis+offsets[:,None]*side
                rays=np.column_stack((hits_start[:,0],np.full(len(offsets),gallery['floor_m']+1.5),hits_start[:,1]))
                hits,idx,_=shell.ray.intersects_location(rays,np.tile([0,-1,0],(len(rays),1)),multiple_hits=False)
                floors=np.full(len(offsets),np.nan);floors[idx]=hits[:,1]
                if not np.isfinite(floors).all():
                    continue
                vertices=[];faces=[];profiles=[]
                for j,offset in enumerate(offsets):
                    valid=np.isfinite(measured[:,j])
                    # First three consecutive hits reduce sensitivity to one stray edge triangle.
                    groups=np.where(np.convolve(valid.astype(int),np.ones(3,dtype=int),mode='valid')==3)[0]
                    if not len(groups):
                        break
                    k=int(groups[0]); reach=stations[k]
                    h=measured[k,j]
                    profiles.append(dict(offset_m=float(offset),gap_m=float(reach),from_m=float(floors[j]),
                                         to_m=float(h),slope=float((h-floors[j])/reach)))
                    for dist,z in ((0,floors[j]),(reach,h)):
                        pt=start+axis*dist+side*offset
                        vertices.append([pt[0],z,pt[1]])
                    if j:
                        t=j*2;faces.extend([[t-2,t-1,t],[t,t-1,t+1]])
                if len(profiles)!=len(offsets):
                    results[f.id]=dict(covered_width=False,profiles=profiles)
                    continue
                mesh=trimesh.Trimesh(np.array(vertices)-origin,faces,process=False)
                if mesh.face_normals[:,1].mean()<0:mesh.invert()
                file=output/(f.id+'-connector.glb');mesh.export(file)
                reloaded=trimesh.load_mesh(file,process=False);reloaded.apply_translation(origin)
                crop=xy[:,1:-1,:].reshape(-1,2)
                z=np.fmax(mesh_heights(reloaded,crop),mesh_heights(surface,crop))
                checks=masked_paths(trace,profiles[len(offsets)//2]['gap_m'])
                results[f.id]=dict(covered_width=True,profiles=profiles,probes=len(z),supported=int(np.isfinite(z).sum()),
                    simulated_gaps=checks)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('campus','landing','trace','output','grade'):
        p.add_argument(k,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    a.grade.write_text(json.dumps(trial(a.campus,a.landing,json.loads(a.trace.read_bytes()),a.output),indent=2)+'\n')
