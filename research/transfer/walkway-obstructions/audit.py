"""Locate mapped pedestrian route intervals buried inside actual exported building solids."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString

from worldblox.campus_building_grade import _world_mesh,feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def audit(folder):
    m=json.loads((folder/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);bs,sc,source=load_map(grid,Path('.cache/osm'),building_passages=True)
    assert source['responses_sha256']==json.loads((folder/'sources.json').read_bytes())['map']['responses_sha256']
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    owners=feature_nodes(scene,m['features'],None)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    bs=[b for b in bs if b[0] in owners]
    index=shapely.STRtree([poly for _,poly,_ in bs])
    cases=[];points=[];stations=[]
    for f in sc.features:
        if f.centerline is None or f.tags.get('highway') not in ('footway','steps','pedestrian','path','cycleway'):continue
        coords=f.centerline
        if not isinstance(coords,LineString):continue
        for j in index.query(coords,predicate='intersects'):
            fid,poly,tags=bs[j]
            segment=coords.intersection(poly.buffer(-.12)).intersection(grid.polygon)
            for line in shapely.get_parts(segment):
                if line.geom_type!='LineString' or line.length<1:continue
                dist=np.linspace(.05,line.length-.05,1+int(np.ceil(line.length/.4)))
                xy=shapely.get_coordinates(shapely.line_interpolate_point(line,dist))
                cases.append((f,fid,tags,len(points),len(xy),line.length))
                points.extend(xy);stations.extend(dist)
    xy=np.asarray(points); ground=np.full(len(xy),np.nan);paving=ground.copy()
    for n in scene.graph.nodes_geometry:
        material=n.rsplit('_',2)[-2]
        target=ground if n.endswith('_ground') else paving if material in {'concrete','pavers','brick','asphalt','gravel','stone'} else None
        if target is None:continue
        tf,key=scene.graph[n]
        box=trimesh.transform_points(trimesh.bounds.corners(scene.geometry[key].bounds),tf)+origin
        valid=((xy>=box.min(axis=0)[[0,2]])&(xy<=box.max(axis=0)[[0,2]])).all(axis=1)
        if valid.any():
            target[valid]=np.fmax(target[valid],mesh_heights(_world_mesh(scene,[n],origin),xy[valid]))
    foot=np.fmax(ground,paving)
    rows=[];mesh_cache={}
    for f,fid,tags,start,count,length in cases:
        ids=np.arange(start,start+count)
        if fid not in mesh_cache:
            mesh_cache[fid]=[_world_mesh(scene,[n],origin) for n in owners[fid] if n.endswith('_building')]
        known=np.isfinite(foot[ids]);occ=np.zeros((3,count),dtype=bool)
        for level,height in enumerate([.35,1.1,1.65]):
            test=np.column_stack((xy[ids[known],0],foot[ids[known]]+height,xy[ids[known],1]))
            for mesh in mesh_cache[fid]:
                occ[level,known]|=mesh.contains(test)
        obstruct=occ[-1]&occ[1]
        runs=np.split(np.flatnonzero(obstruct),1+np.flatnonzero(np.diff(np.flatnonzero(obstruct))!=1))
        largest=max(runs,key=len)
        record=dict(way=f.id,building=fid,name=tags.get('name'),building_type=tags.get('building:part',tags.get('building')),
                    tags=f.tags,length_m=length,probes=count,known=int(known.sum()),body_hits=int(obstruct.sum()),
                    longest_blocked_probes=len(largest),low_only=int((occ[0]&~obstruct).sum()))
        if len(largest):
            center=ids[largest[len(largest)//2]]
            record.update(location=[*xy[center],foot[center]],longest_m=stations[ids[largest[-1]]]-stations[ids[largest[0]]])
        rows.append(record)
    return dict(intervals=len(rows),probes=len(points),body_hits=sum(r['body_hits'] for r in rows),
                cases=sorted(rows,key=lambda r:-r.get('longest_m',0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(audit(a.folder),indent=2)+'\n')
