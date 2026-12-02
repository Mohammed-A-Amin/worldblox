"""Inspect each mapped exterior mouth using rays in the final shell/terrain/paving scene."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights


def run(source,variant,receipt):
    m=json.loads((source/'manifest.json').read_bytes());origin=np.array(m['assembled_origin_east_up_south_m'])
    grid=Grid(m['bounds_wsen']);buildings,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    slots={f.id:f for f in sc.features}
    scene=trimesh.load_scene(variant/'campus.glb',process=False)
    result=[]
    for row in receipt.values():
        fid=row['feature'];poly=next(p for k,p,_ in buildings if k==fid)
        name=fid+'_ring_trial'
        nodes=[name] if name in scene.graph.nodes_geometry else [n for n in feature_nodes(scene,m['features'],None)[fid] if n.endswith('_building')]
        shell=_world_mesh(scene,nodes,origin)
        for way in row['access_ways']:
            line=slots[way].centerline
            for pt in shapely.get_parts(line.intersection(poly.boundary)):
                if pt.geom_type!='Point':continue
                s=line.project(pt);dist=np.array([-.7,-.35,-.08,.08,.35,.7])
                if s+dist[0]<0 or s+dist[-1]>line.length:continue
                coords=shapely.get_coordinates(shapely.line_interpolate_point(line,s+dist))
                d=coords[-1]-coords[0];d/=np.linalg.norm(d)
                xy=np.concatenate([coords+d[::-1]*[-1,1]*v for v in [-.35,0,.35]])
                outside=~shapely.contains_xy(poly,xy[:,0],xy[:,1])
                heights=np.full(len(xy),np.nan)
                for n in scene.graph.nodes_geometry:
                    if n.rsplit('_',2)[-2] not in {'concrete','pavers','brick','stone','asphalt','gravel'} and not n.endswith('_ground'):continue
                    tf,g=scene.graph[n];bounds=trimesh.transform_points(trimesh.bounds.corners(scene.geometry[g].bounds),tf)+origin
                    if (bounds.max(axis=0)[[0,2]]<xy.min(axis=0)).any() or (bounds.min(axis=0)[[0,2]]>xy.max(axis=0)).any():continue
                    heights=np.fmax(heights,mesh_heights(_world_mesh(scene,[n],origin),xy))
                if not np.isfinite(heights).all():continue
                # A measured exterior floor sets ray height continuously across the mouth.
                eye=float(np.median(heights[outside])+1.65)
                probes=np.column_stack((xy[:,0],np.full(len(xy),eye),xy[:,1]))
                hits,ids,_=shell.ray.intersects_location(probes,np.tile([0,-1,0],(len(xy),1)),multiple_hits=False)
                if len(ids):heights[ids]=np.fmax(heights[ids],hits[:,1])
                rows=heights.reshape(3,-1)
                result.append(dict(way=way,station_m=s,eye_inside=int(shell.contains(probes).sum()),heights_m=rows.tolist(),
                     max_boundary_step_m=float(np.max(abs(rows[:,2]-rows[:,3]))),largest_sampled_change_m=float(abs(np.diff(rows)).max())))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','variant','grade','output'):p.add_argument(k,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.source,a.variant,json.loads(a.grade.read_bytes())),indent=2)+'\n')
