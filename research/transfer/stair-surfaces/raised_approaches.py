"""Raise the path side at surveyed joints where the terminal stair already fits the ground."""
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import PALETTE,linear_colors,write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1]/"world-feature-inventory"))
from package_hedges import RoofAssembly,append_mesh,digest


def select(audit, screen):
    locations={(r["stair"],r["path"]):r for r in screen}
    for rec in audit:
        measurement=rec["primary"]
        if "extrapolated_difference_m" not in measurement:
            continue
        join=locations[rec["stair"],rec["path"]]
        stair,path=join["lane_heights_m"][1][4:6]
        if abs(measurement["stair"]["height_m"]-stair)<.06 and measurement["path"]["height_m"]-path>.10:
            yield rec,join


def path_surface(line,width,floor,survey):
    # The outermost 2 cm stay inside the mapped route. The final section dips
    # slightly below the existing path to avoid overlapping coplanar surfaces.
    length=min(3.5,line.length*.9)
    ds=np.linspace(0,length,1+int(np.ceil(length/.15)))
    lateral=np.linspace(-width/2+.02,width/2-.02,7)
    def xyz(ds):
        return shapely.get_coordinates(shapely.line_interpolate_point(line,ds))
    xy=xyz(ds)
    vec=xyz(np.minimum(ds+.02,line.length))-xyz(np.maximum(0,ds-.02))
    normal=vec[:,::-1]*[-1,1]/np.linalg.norm(vec,axis=1)[:,None]
    plan=xy[:,None,:]+normal[:,None,:]*lateral[None,:,None]
    # Sample slightly inside this path at its first station rather than its neighboring tread.
    probes=plan.copy()
    probes[0]+=.04*vec[0]/np.linalg.norm(vec[0])
    base=mesh_heights(floor,probes.reshape(-1,2)).reshape(plan.shape[:2])
    if not np.isfinite(base).all():
        raise ValueError("Approach has a missing base sample")
    desired=survey["height_m"]+survey["slope"]*ds[:,None]
    t=np.minimum(1,(length-ds)/min(1.5,length))[:,None]
    top=base-.012+t*np.maximum(0,desired-base+.012)
    lower=np.minimum(base,top)-.09
    xyz_vertices=[np.stack((plan[...,0],y,plan[...,1]),axis=-1).reshape(-1,3) for y in (top,lower)]
    ids=np.arange(base.size).reshape(base.shape)
    faces=[]
    for a,b,c,d in zip(ids[:-1,:-1].flat,ids[1:,:-1].flat,ids[1:,1:].flat,ids[:-1,1:].flat):
        faces.extend([[a,b,c],[a,c,d]])
    bottom=(np.asarray(faces)[:,::-1]+base.size).tolist()
    boundary=np.r_[ids[:,0],ids[-1,1:],ids[-2::-1,-1],ids[0,-2:0:-1]]
    for a,b in zip(boundary,np.roll(boundary,-1)):
        faces.extend([[a,b+base.size,b],[a,a+base.size,b+base.size]])
    mesh=trimesh.Trimesh(np.vstack(xyz_vertices),faces+bottom,process=True)
    mesh.fix_normals()
    assert mesh.is_volume
    return mesh


def run(base,audit,screen,out):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    assert digest(base/"campus.glb")==m["assembly_sha256"]
    grid=Grid(m["bounds_wsen"]);_,sc,map_src=load_map(grid,Path(".cache/osm"))
    assert src["map"]["responses_sha256"]==map_src["responses_sha256"]
    features={f.id:f for f in sc.features}
    origin=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    work={}; cameras=[]; records=[]
    for rec,join in select(audit,screen):
        f=features[rec["path"]]
        line=f.centerline if rec["path_end"]==0 else f.centerline.reverse()
        tile,=[t for t in grid.tiles() if t.polygon.covers(line.interpolate(.2))]
        nodes=[n for n in scene.graph.nodes_geometry if n.startswith(tile.key+"_") and re.search(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$",n)]
        floor=_world_mesh(scene,nodes,origin)
        mesh=path_surface(line,f.geometry.area/f.centerline.length,floor,rec["primary"]["path"])
        if not shapely.intersects_xy(tile.polygon,*mesh.vertices[:,[0,2]].T).all():
            raise ValueError("Approach crosses a tile boundary")
        mesh.visual.vertex_colors=linear_colors([[*PALETTE[f.material],255]])[0]
        node=tile.key+"_stair_join_"+f.id+"_"+f.material+"_0"
        work.setdefault(tile.key,[]).append((node,mesh))
        z=rec["primary"]["path"]["height_m"]
        a=np.asarray(line.interpolate(min(3,line.length*.8)).coords[0])
        b=np.asarray(line.coords[0])
        eye_height=mesh_heights(floor,a[None,:])[0]+1.65
        cameras.append(dict(eye=([a[0],eye_height,a[1]]-origin).tolist(),target=([b[0],z+.4,b[1]]-origin).tolist()))
        records.append(dict(stair=rec["stair"],path=f.id,node=node,primary_path=rec["primary"]["path"]))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg"))
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    for t in m["tiles"]:
        parts=work.get(t["id"],[])
        if not parts:continue
        path=out/t["glb"];raw=RoofAssembly(path.read_bytes())
        for name,mesh in parts:
            mesh.apply_translation(-origin-np.array(t["translation_in_assembled_m"]))
            for writer in (raw,assembly):
                append_mesh(writer,name,mesh,t["id"]+"_ground")
            tris=len(mesh.faces)
            t["triangles"]+=tris;t["meshes"]+=1;q["triangles"]+=tris;q["mesh_count"]+=1
            q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],tris)
        raw.write(path);t["sha256"]=digest(path)
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    src["surveyed_stair_approaches"]=records
    for k,v in [("manifest",m),("sources",src),("quality",q),("cameras",cameras)]:write_json(out/(k+".json"),v)
    verify(out)


if __name__=="__main__":
    base,audit,screen,out=map(Path,sys.argv[1:]);run(base,json.loads(audit.read_bytes()),json.loads(screen.read_bytes()),out)
