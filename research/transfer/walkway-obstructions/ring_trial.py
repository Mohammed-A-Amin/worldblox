"""Carve explicitly mapped covered perimeter walks with shared exterior access."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import box
from ring_bays import bays
from walk_readback import inspect
from level import floor_field, terrace_level

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.terrain import TerrainFaces


def outdoor(f):
    t=f.tags
    return (f.centerline is not None and t.get('highway') in ('footway','path','pedestrian') and
            all(t.get(k,'0') in ('0','ground') for k in ('layer','level')) and
            t.get('indoor','no')=='no' and t.get('tunnel','no')=='no')


def run(source,out,surveys,open_bays=False,measured=False,sill=False,spacing=4.,carry=False,continuous=False,terrace=False,ray_data=None):
    m=json.loads((source/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);buildings,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(source/'campus.glb',process=False)
    owners=feature_nodes(scene,m['features'],None)
    rows={};cameras=[];checks=[]
    for route in sc.features:
        if not outdoor(route) or route.tags.get('covered')!='yes' or not route.centerline.is_ring:continue
        line=route.centerline
        hosts=[(fid,p,t) for fid,p,t in buildings if p.covers(line) and fid in owners]
        if len(hosts)!=1:continue
        fid,host,t=hosts[0]
        samples=shapely.line_interpolate_point(line,np.arange(0,line.length,1))
        if np.max(shapely.distance(samples,host.exterior))>5:continue
        links=[f for f in sc.features if outdoor(f) and f.id!=route.id and
               bool(set(line.coords).intersection(f.centerline.coords)) and
               f.centerline.difference(host).length>1 and .1<f.centerline.intersection(host).length<8]
        if not links:continue
        nodes=[n for n in owners[fid] if n.endswith('_building')]
        if len(nodes)!=1:continue
        node=nodes[0];shell=_world_mesh(scene,nodes,origin);shell.merge_vertices()
        region=shapely.union_all([route.geometry,*[f.geometry.intersection(host.buffer(.30)) for f in links]])
        tiles=[]
        for item in m['tiles']:
            bounds=item['bounds_east_south_m']
            if box(*bounds).intersects(region.buffer(2)):
                tiles.append((bounds,TerrainFaces(bounds,np.load(source/'terrain'/(item['id']+'.npy')))))
        def foot(xy):
            h=np.full(len(xy),np.nan)
            for bounds,grid_ground in tiles:
                w,n,e,s=bounds;take=(xy[:,0]>=w)&(xy[:,0]<=e)&(xy[:,1]>=n)&(xy[:,1]<=s)
                if take.any():h[take]=grid_ground.height(xy[take])
            assert np.isfinite(h).all()
            return h+.014
        terrain=foot
        residuals={}
        if measured:
            raw=extract(grid,region.buffer(.5),surveys[0],classes=(0,1,2,6,8),point_source_ids=True)
            for strip in np.unique(raw[:,5]):
                train=raw[:,5]!=strip
                test=raw[~train]
                test=test[(test[:,3]==test[:,4])&(abs(test[:,2]-terrain(test[:,:2]))<2.1)]
                if len(test):
                    old=terrain(test[:,:2]);proposed=floor_field(raw[train],terrain,line if carry else None,continuous)(test[:,:2])
                    residuals[str(int(strip))]=dict(n=len(test),baseline_median_m=float(np.median(abs(old-test[:,2]))),
                        fitted_median_m=float(np.median(abs(proposed-test[:,2]))),baseline_mae_m=float(abs(old-test[:,2]).mean()),
                        fitted_mae_m=float(abs(proposed-test[:,2]).mean()))
            foot=floor_field(raw,terrain,line if carry else None,continuous)
        deck=None
        if terrace:
            cloud=extract(grid,line.buffer(1.35),surveys[0],classes=(0,1,2,6,8))
            deck=terrace_level(cloud,terrain,line)
            if deck is not None:
                foot=lambda xy: np.full(len(xy),deck['elevation_m'])
        # Cell boundaries introduce intermediate height stations along long sides.
        west,north,east,south=region.bounds
        solids=[]
        for x in np.arange(np.floor(west/spacing)*spacing,east,spacing):
            for z in np.arange(np.floor(north/spacing)*spacing,south,spacing):
                clipped=region.intersection(box(x,z,x+spacing,z+spacing))
                for p in shapely.get_parts(clipped):
                    if p.geom_type!='Polygon' or p.area<.00001:continue
                    body=trimesh.creation.extrude_polygon(p,1)
                    xy=body.vertices[:,:2].copy()
                    level=foot(xy)
                    offset=np.full(len(xy),-.12)
                    if sill:
                        offset+=.12*np.clip((level-terrain(xy))/.15,0,1)
                    if deck is not None:offset[:]=0.0
                    h=level+np.where(body.vertices[:,2]>.5,2.65,offset)
                    body.vertices=np.column_stack((xy[:,0],h,xy[:,1]))
                    body.invert();solids.append(body)
        openings=[]
        if open_bays:
            cloud=extract(grid,line.buffer(7),surveys[0],classes=(0,1,2,6,8))
            openings=bays(line,host,cloud,foot)
            if ray_data is not None and deck is not None:
                from terrace_apertures import proposals
                extra=proposals(host,line,deck['elevation_m'],ray_data)
                for _,meta in extra:
                    meta.update(length_m=meta['hi_m']-meta['lo_m'],floor_m=deck['elevation_m'],source='projected_floor_rays')
                openings.extend(extra)
            for shape,meta in openings:
                solid=trimesh.creation.extrude_polygon(shape,2.77)
                x,z,y=solid.vertices.T
                base=deck['elevation_m'] if deck is not None else meta['floor_m']-.12
                solid.vertices=np.column_stack((x,y+base,z))
                solid.invert();solids.append(solid)
        trial=trimesh.boolean.difference([shell,*solids],engine='manifold')
        trial.vertices-=origin;trial.visual.face_colors=[175,169,155,255]
        name=fid+'_ring_trial';scene.delete_geometry(scene.graph[node][1]);scene.add_geometry(trial,node_name=name,geom_name=name)
        survey_grade={}
        for survey in surveys:
            p=extract(grid,region,survey,classes=(0,1,2,6,8))
            diff=p[:,2]-foot(p[:,:2])
            survey_grade[survey]=dict(returns=len(p),floor_band=int((abs(diff)<.25).sum()),
                body_band=int(((diff>.45)&(diff<2.2)).sum()))
        row=dict(building=t.get('name'),feature=fid,mapped_ring_m=line.length,access_ways=[f.id for f in links],
                 surveys=survey_grade,applied_clearance_m=2.65,volume=bool(trial.is_volume),faces=len(trial.faces))
        if deck is not None:row['terrace_consensus']=deck
        row['floor_strip_grade']=residuals
        row['openings']=[meta for _,meta in openings]
        if measured:
            mask=shapely.contains_xy(region.buffer(-.15),*raw[:,:2].T)&(raw[:,3]==raw[:,4])
            close=raw[mask]
            close=close[abs(close[:,2]-foot(close[:,:2]))<.18]
            # Score the exported geometry during readback, rather than the vertex height proposal.
            row['_floor_points']=close[:,:3]
        rows[route.id]=row
        for f,segment in [(route,line),*((f,f.centerline.intersection(host)) for f in links)]:
            for part in shapely.get_parts(segment):
                if part.geom_type!='LineString':continue
                st=np.arange(.2,part.length-.1,.35)
                if not len(st):continue
                def at(s):return shapely.get_coordinates(shapely.line_interpolate_point(part,s))
                xy=at(st);v=at(st+.08)-at(st-.08);v/=np.linalg.norm(v,axis=1)[:,None]
                pts=np.concatenate([xy+off*v[:,::-1]*[-1,1] for off in [-.35,0,.35]])
                floor=foot(pts)
                probes=np.concatenate([np.column_stack((pts[:,0],floor+h,pts[:,1])) for h in [.35,1.1,1.65]])
                checks.append((row,name,f.id,shell,probes))
        if openings:
            _,meta=max(openings,key=lambda pair:pair[1]['length_m'])
            mid=np.array(meta['midpoint']);v=np.array(meta['outward']);h=meta['floor_m']
            eye=mid+v*(meta['outer_m']+4);target=mid
            cameras.append(dict(eye=(np.r_[eye[0],h+1.62,eye[1]]-origin).tolist(),target=(np.r_[target[0],h+1.55,target[1]]-origin).tolist()))
        for st in [.12,.62]:
            eye,target=[shapely.get_coordinates(shapely.line_interpolate_point(line,[st*line.length+ds]))[0] for ds in [0,7]]
            h=foot(np.array([eye,target]))
            cameras.append(dict(eye=(np.r_[eye[0],h[0]+1.62,eye[1]]-origin).tolist(),target=(np.r_[target[0],h[1]+1.55,target[1]]-origin).tolist()))
    scene.export(out/'campus.glb')
    reload=trimesh.load_scene(out/'campus.glb',process=False)
    for row,name,way,shell,probes in checks:
        new=_world_mesh(reload,[name],origin)
        if '_floor_points' in row:
            observed=row.pop('_floor_points')
            eyes=observed[:,[0,2,1]].copy();eyes[:,1]+=1.15
            directions=np.tile([0,-1,0],(len(eyes),1))
            hits,ids,_=new.ray.intersects_location(eyes,directions,multiple_hits=False)
            row['shell_floor_readback']=dict(reference=len(eyes),shell_hits=len(ids),mae_m=float(abs(hits[:,1]-observed[ids,2]).mean()) if len(ids) else None)
        if 'visible_bays' not in row:
            visible=0
            for aperture in row['openings']:
                xy=np.array(aperture['midpoint'])
                v=np.array(aperture['outward'])
                eye=np.r_[xy[0],aperture['floor_m']+1.5,xy[1]]
                hits,_,_=new.ray.intersects_location([eye],[np.r_[v[0],0.,v[1]]],multiple_hits=False)
                visible+=int(not len(hits) or np.linalg.norm(hits[0]-eye)>aperture['outer_m']+.1)
            row['visible_bays']=visible
        np.save(out/(way+'-probes.npy'),probes)
        row.setdefault('composed',{})[way]=inspect(reload,origin,new,probes)
        row.setdefault('route_checks',[]).append(dict(way=way,probes=len(probes),before=int(shell.contains(probes).sum()),after=int(new.contains(probes).sum())))
    (out/'cameras.json').write_text(json.dumps(cameras)+'\n')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out','grade'):p.add_argument(k,type=Path)
    p.add_argument('surveys',nargs=2)
    p.add_argument("--open-bays",action="store_true")
    p.add_argument("--measured-floor",action="store_true")
    p.add_argument("--raised-sill",action="store_true")
    p.add_argument("--spacing",type=float,choices=[1.,2.,4.],default=4.)
    p.add_argument("--carry",action="store_true")
    p.add_argument("--continuous",action="store_true")
    p.add_argument("--terrace",action="store_true")
    p.add_argument("--ray-data",type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    a.grade.write_text(json.dumps(run(a.source,a.out,a.surveys,a.open_bays,a.measured_floor,a.raised_sill,a.spacing,a.carry,a.continuous,a.terrace,np.load(a.ray_data) if a.ray_data else None),indent=2)+'\n')
