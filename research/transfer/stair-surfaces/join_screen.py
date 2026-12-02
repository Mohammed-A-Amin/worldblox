"""Measure signed height changes where a mapped outdoor stair connects to a footway."""
from collections import defaultdict
from pathlib import Path
import json
import re
import sys
import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def endpoint(line, vertex, distance):
    return np.array(line.interpolate(distance if vertex==0 else line.length-distance).coords[0])


def run(package):
    m=json.loads((package/"manifest.json").read_bytes())
    grid=Grid(m["bounds_wsen"])
    _,sc,source=load_map(grid,Path(".cache/osm"))
    assert source["responses_sha256"]==json.loads((package/"sources.json").read_bytes())["map"]["responses_sha256"]
    paths=defaultdict(list)
    stairs=[]
    for f in sc.features:
        if f.tags.get("level","0")!="0" or f.tags.get("indoor")=="yes" or f.centerline is None or f.centerline.length<.7:
            continue
        if f.kind=="steps":
            stairs.append(f)
        elif f.kind=="road" and f.tags.get("highway") in {"path","footway","pedestrian"}:
            for end in (0,-1):
                paths[f.centerline.coords[end]].append((f,end))
    rows=[]
    samples=[]
    for stair in stairs:
        for se in (0,-1):
            joint=stair.centerline.coords[se]
            for path,pe in paths[joint]:
                sa=np.asarray(joint)-endpoint(stair.centerline,se,.4)
                pa=endpoint(path.centerline,pe,.4)-joint
                sa/=np.linalg.norm(sa); pa/=np.linalg.norm(pa)
                if sa@pa<.5:
                    continue
                half=min(.4,.25*min(f.geometry.area/f.centerline.length for f in (stair,path)))
                # Share the crosswise axis at the joint to keep lateral lanes continuous.
                direction=sa+pa
                cross=direction[::-1]*[-1,1]/np.linalg.norm(direction)
                stations=np.arange(-.45,.46,.1)
                xy=np.array([endpoint(stair.centerline,se,-d) if d<0 else endpoint(path.centerline,pe,d) for d in stations])
                lanes=np.stack([xy+k*cross for k in (-half,0,half)])
                if not shapely.intersects_xy(grid.polygon,*lanes.reshape(-1,2).T).all():
                    continue
                samples.append(lanes);rows.append(dict(stair=stair.id,path=path.id,stair_end=se,path_end=pe,joint=list(joint),
                    name=stair.tags.get("name") or path.tags.get("name"),offset_m=half))
    scene=trimesh.load_scene(package/"campus.glb",process=False)
    origin=np.asarray(m["assembled_origin_east_up_south_m"])
    xy=np.concatenate(samples).reshape(-1,2)
    heights=np.full(len(xy),np.nan)
    for t in grid.tiles():
        i=np.flatnonzero(shapely.intersects_xy(t.polygon,*xy.T))
        if len(i):
            names=[n for n in scene.graph.nodes_geometry if n.startswith(t.key+"_") and re.search(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$",n)]
            heights[i]=mesh_heights(_world_mesh(scene,names,origin),xy[i])
    for row,z in zip(rows,heights.reshape(len(rows),3,10),strict=True):
        row["complete"]=bool(np.isfinite(z).all())
        if row["complete"]:
            row["join_deltas_m"]=(z[:,5]-z[:,4]).round(4).tolist()
            row["largest_nearby_m"]=abs(np.diff(z)).max(axis=1).round(4).tolist()
            row["lane_heights_m"]=z.round(4).tolist()
    return rows


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=1))
