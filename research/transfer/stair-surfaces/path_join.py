"""Fit a dirt approach to observed ground with an explicit final tread constraint."""
import json
from pathlib import Path
import sys
import shutil
import numpy as np
import trimesh
import shapely
from shapely.geometry import LineString
from shapely.ops import substring
from bed import bed
from package_stairs import RoofAssembly,digest,replace_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.verify import verify


def fit(points, final_height):
    # Alternate 0.5 m bins for evaluation and fitting. Each occupied fit bin votes once.
    station = points[:,0]
    bins = np.floor(station/.5).astype(int)
    centers = [[0,final_height]]
    for b in np.unique(bins):
        if b%2==0 and b<17:
            group = points[bins==b]
            centers.append(np.median(group[:,[0,3]],axis=0).tolist())
    if len(centers)<4:
        raise ValueError("Insufficient approach data")
    return np.array(centers)


def run(base, observation, out, stair_id, path_id, overlap=False):
    m,q,src = [json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    assert digest(base/"campus.glb")==m["assembly_sha256"]
    grid=Grid(m["bounds_wsen"]);_,scene,_=load_map(grid,Path(".cache/osm"))
    features={f.id:f for f in scene.features}
    f=features[path_id];stair=features[stair_id]
    assert stair.centerline.coords[-1]==f.centerline.coords[0]
    line=f.centerline
    profile=fit(np.asarray(observation["flights"]["primary"]),src["stair_profile_trial"][stair_id]["heights_m"][-1])
    segment=substring(line,0,12)
    tile,=[t for t in grid.tiles() if t.polygon.covers(segment.buffer(.86,cap_style="flat"))]
    t=next(v for v in m["tiles"] if v["id"]==tile.key)
    sc=trimesh.load_scene(base/t["glb"],process=False)
    offset=np.array(m["assembled_origin_east_up_south_m"])+t["translation_in_assembled_m"]
    name,=[n for n in sc.graph.nodes_geometry if n.startswith(tile.key+"_"+f.material+"_")]
    old=sc.geometry[sc.graph[name][1]]
    footprint=f.geometry.buffer(.001)
    assert shapely.intersects_xy(footprint,*(old.vertices[:,[0,2]]+offset[[0,2]]).T).all()
    assert old.body_count==1
    mesh=old.subdivide().subdivide()
    xy=mesh.vertices[:,[0,2]]+offset[[0,2]]
    ds=shapely.line_locate_point(line,shapely.points(xy))
    # Recover original top from its planar source triangles at boundary vertices too.
    near=np.array([line.interpolate(min(line.length,max(.001,x))).coords[0] for x in ds])
    query=xy*.99999+near*.00001-offset[[0,2]]
    top=mesh_heights(old,query)
    weight=np.clip((12-ds)/(12-profile[-1,0]),0,1)
    use=weight>0
    assert np.isfinite(top[use]).all()
    desired=np.interp(ds,profile[:,0],profile[:,1])
    mesh.vertices[use,1]+=weight[use]*(desired[use]-offset[1]-top[use])
    direction=np.subtract(line.coords[1],line.coords[0])
    direction/=np.linalg.norm(direction)
    if overlap:
        blend=np.clip(1-ds/.6,0,1)
        # Lap under the last tread to seal the wedge between differently oriented ends.
        mesh.vertices[:,0]-=.10*blend*direction[0]
        mesh.vertices[:,2]-=.10*blend*direction[1]
        mesh.vertices[:,1]-=.006*blend
    mesh.visual.vertex_colors=np.tile(old.visual.vertex_colors[0],(len(mesh.vertices),1))
    assert mesh.is_volume
    land=tile.key+"_ground"
    ground=sc.geometry[sc.graph[land][1]]
    bounds=np.linspace(0,segment.length,61)
    mid=(bounds[:-1]+bounds[1:])/2
    pts=shapely.get_coordinates(shapely.line_interpolate_point(line,mid))
    current=mesh_heights(old,pts-offset[[0,2]])+offset[1]
    desired=np.interp(mid,profile[:,0],profile[:,1])
    levels=current+(desired-current)*np.clip((12-mid)/(12-profile[-1,0]),0,1)
    if overlap:
        segment=LineString([np.array(line.coords[0])-.30*direction,*segment.coords])
        bounds=np.r_[0,bounds+.30]
        levels=np.r_[profile[0,1],levels]
    cutter=bed(segment,f.geometry.area/line.length,levels,0,len(levels)-1,bounds)
    cutter.apply_translation(-offset)
    carved=trimesh.boolean.difference([ground,cutter],engine="manifold")
    def design(v):
        return np.c_[v[:,[0,2]],np.ones(len(v))]
    uv=np.linalg.lstsq(design(ground.vertices),ground.visual.uv,rcond=None)[0]
    np.testing.assert_allclose(design(ground.vertices)@uv,ground.visual.uv,atol=1e-6)
    carved.visual=trimesh.visual.texture.TextureVisuals(uv=design(carved.vertices)@uv,material=ground.visual.material)
    assert carved.is_volume
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png"))
    for path in (out/t["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        replace_mesh(raw,name,mesh);replace_mesh(raw,land,carved);raw.write(path)
    delta=len(carved.faces)+len(mesh.faces)-len(old.faces)-len(ground.faces)
    q["triangles"]+=delta
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(mesh.faces),len(carved.faces))
    t.update(sha256=digest(out/t["glb"]),triangles=t["triangles"]+delta)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    src["stair_path_join"]=dict(stair=stair_id,path=path_id,profile=profile.tolist(),fade_end_m=12,overlap_m=.10 if overlap else 0)
    cams=json.loads((base/"cameras.json").read_bytes())
    origin=np.asarray(m["assembled_origin_east_up_south_m"])
    a=np.array(stair.centerline.interpolate(stair.centerline.length-2.5).coords[0])
    b=np.array(line.interpolate(2).coords[0])
    cams.append(dict(eye=([a[0],profile[0,1]+1.48,a[1]]-origin).tolist(),
                     target=([b[0],profile[0,1]+.85,b[1]]-origin).tolist()))
    for key,value in [("manifest",m),("quality",q),("sources",src),("cameras",cams)]:
        write_json(out/(key+".json"),value)
    verify(out)


if __name__=="__main__":
    base, observation, out=map(Path,sys.argv[1:4])
    run(base,json.loads(observation.read_bytes()),out,*sys.argv[4:6],overlap="--overlap" in sys.argv[6:])
