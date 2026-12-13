import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely import LineString, Polygon
import trimesh

from benchmark_native import once

HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA))
from verify_area import DETAIL, BUILDING, NODE, OUTLINE, OLDER, FIT, native_geometry, combine, metrics, mesh_heights

REVIEW=json.loads((AREA/"review.json").read_text())
PROPOSAL=REVIEW["proposed_changes"][0]
ASSET=AREA/"oxford-wall-projection.glb"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
RAW_OFFSET=np.array(PROPOSAL["transform"]["translation_to_world_m"])
EDGE=json.loads(Path("build/wall-observability/edges.json").read_text())["features"]["w109187426-e0002"]
CENTER=np.array(EDGE["start"])
FRAME=np.array([EDGE["axis"],EDGE["outward"]])
LENGTH=EDGE["length_m"]
WALL="r00_c00_w109187426_0_0_0_building-wall-finish"
HOST="Collision-r00_c00_w109187426_0_0_0_building"


def world_mesh(path=ASSET):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROPOSAL["mesh_sha256"]:
        raise ValueError("Frozen Oxford ledge asset differs")
    scene=trimesh.load_scene(path,process=False)
    transform,key=scene.graph[NODE]
    mesh=scene.geometry[key].copy().apply_transform(transform).apply_translation(RAW_OFFSET)
    mesh.merge_vertices(merge_tex=True,merge_norm=True)
    if not mesh.is_volume or len(mesh.faces)!=144:
        raise ValueError("Frozen Oxford ledge is not the specified closed geometry")
    return mesh


def to_local(points):
    return (points-CENTER)@FRAME.T


def to_world(points):
    return points@FRAME+CENTER


def project_polygon(triangles):
    polygons=shapely.polygons(to_local(triangles[:,:,[0,2]]))
    return shapely.union_all(polygons[shapely.is_valid(polygons)])


def depth_samples(line,stations,label):
    values=[]
    for station in stations:
        cut=LineString(((station,-2.),(station,6.)))
        hit=shapely.get_coordinates(line.intersection(cut))
        if not len(hit):
            values.append([None,None])
            continue
        depths=hit[:,1]
        values.append([float(depths.min()),float(depths.max())])
    return dict(label=label,missing=sum(lo is None for lo, _ in values),values=values)


def wall_sections(triangles,height):
    section=trimesh.intersections.mesh_plane(combine([triangles]),[0,1,0],[0,height,0])
    local=to_local(section[:,:,[0,2]])
    # Follow only the packed parking-facing span around the mapped e0002 edge.
    return shapely.union_all([LineString(row) for row in local
        if np.all(np.abs(row[:,1])<.7) and np.ptp(row[:,0])>1.e-5])


def main(path):
    origin=ORIGIN
    patch=world_mesh()
    footprint=project_polygon(patch.triangles)
    y=float(patch.bounds[:,1].mean())
    stations=np.linspace(max(footprint.bounds[0],0)+.02,min(footprint.bounds[2],LENGTH)-.02,150)
    nearby=[]
    packed={}
    ground=[]
    bounds=patch.bounds[:,[0,2]]
    for entry,name,xyz in native_geometry(path,origin,{"r00_c00"}):
        if name==WALL or entry["node"]==HOST:
            packed[entry["node"]]=xyz
        if entry.get("collisionProxy"):
            continue
        xz=xyz[:,:,[0,2]]
        close=((xz.min(axis=1)<=bounds[1]) & (xz.max(axis=1)>=bounds[0])).all(axis=1)
        nearby.append(xyz[close])
        if entry.get("walkable"):
            ground.append(xyz[close])
    old=np.load(OLDER)["points"]
    outline=shapely.from_wkb(OUTLINE.read_bytes())
    probes=old[shapely.contains_xy(outline,*old[:,:2].T)]
    base=mesh_heights(combine(nearby),probes[:,:2])
    support=mesh_heights(combine(ground),probes[:,:2])
    combined=np.fmax(base,mesh_heights(patch,probes[:,:2]))
    wall=wall_sections(packed[WALL],y)
    host=wall_sections(packed[HOST],y)
    samples=[depth_samples(item,stations,label) for item,label in ((footprint,"observed_ledge"),(wall,"wall_finish"),(host,"structural_collider"))]
    summary=dict(native_source_sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest(),
            pose={"center":CENTER.tolist(),"frame":FRAME.tolist(),"edge_length_m":LENGTH},
            photo_plane_midheight_m=y,
            observed_footprint_bounds_m=footprint.bounds,
            observed_footprint_type=footprint.geom_type,
            material=patch.visual.kind,
            observed_wall_distance_m=footprint.distance(wall),
            station_count=len(stations),stations_m=stations.tolist(),sections=samples,
            clearance_at_observed_projection_m=float(patch.bounds[0,1]-np.nanmax(support)),
            packed_baseline=metrics(base,probes[:,2]),packed_with_ledge=metrics(combined,probes[:,2]))
    (HERE/"v8-oxford-fit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({**summary,"stations_m":len(stations),"sections":[
        dict(label=s["label"],missing=s["missing"],bounds=np.ptp(np.array(
            [r for r in s["values"] if r[0] is not None]),axis=0).tolist())
        for s in samples]},indent=2))

if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else once(DETAIL/".ground-photo-campus-v8-stage")
    main(path)
