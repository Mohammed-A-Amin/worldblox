"""Test an opening over a mapped stair that shares an endpoint with the covered walk."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring
import trimesh

sys.path.append(str(Path(__file__).resolve().parents[1]/'entrance-relief'))
from restore_surveyed_gallery import package_shell
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run(base,out):
    root=Path(__file__).parent
    source=json.loads((root/'evans-stair-ownership.json').read_bytes())
    manifest=json.loads((base/'manifest.json').read_bytes())
    levels=next(t['experimental_stair_profile']['levels_m'] for t in manifest['tiles']
                if t.get('experimental_stair_profile',{}).get('way')==source['way'])
    line=LineString(source['ends'])
    solids=[]
    # Piecewise-linear clearance above the higher adjacent tread at each joint.
    # The emitted tread supplies the walking surface; leave space below its edge.
    for i,h in enumerate(levels):
        lo=i/len(levels);hi=(i+1)/len(levels)
        part=substring(line,lo,hi,normalized=True)
        poly=part.buffer(source['width_m']/2+.06,cap_style='flat')
        mesh=trimesh.creation.extrude_polygon(poly,1)
        east,south,up=mesh.vertices.T.copy()
        start,end=np.asarray(part.coords)
        t=np.clip((np.column_stack((east,south))-start)@(end-start)/np.sum((end-start)**2),0,1)
        prev=levels[max(i-1,0)];following=levels[min(i+1,len(levels)-1)]
        floor=(1-t)*min(prev,h)+t*min(following,h)-.12
        ceiling=(1-t)*max(prev,h)+t*max(following,h)+2.45
        mesh.vertices=np.column_stack((east,np.where(up>.5,ceiling,floor),south))
        mesh.invert()
        solids.append(mesh)
    profile=dict(way=source['way'],width_m=source['width_m'],assumed_headroom_m=2.45,source_assembly_sha256=manifest['assembly_sha256'])
    def carve(shell):
        return trimesh.boolean.difference([shell,*solids],engine='manifold')
    result=package_shell(base,out,'r6411209','experimental_stair_access',profile,carve)
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    _,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    ring=next(f.centerline for f in sc.features if f.id=='w1365665765')
    eye=ring.interpolate(ring.project(Point(line.coords[0]))-2)
    target=line.interpolate(1.5)
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    cams=json.loads((base/'cameras.json').read_bytes())
    camera_height=round(levels[0]+1.6,1)
    cams[0]=dict(eye=([eye.x,camera_height,eye.y]-origin).tolist(),
                 target=([target.x,camera_height-.05,target.y]-origin).tolist())
    (out/'cameras.json').write_text(json.dumps(cams))
    return result


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
