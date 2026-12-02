"""Close bounded air gaps below existing seat supports on the assembled campus."""
import argparse
import json
from pathlib import Path
from shapely.geometry import Point
import shutil

import numpy as np
import trimesh
from package_hedges import RoofAssembly,append_mesh,digest
from worldblox.export import PALETTE,linear_colors,write_json
from worldblox.grid import Grid
from worldblox.verify import verify


def first_surface(scene,points):
    """Nearest surface below each probe, including platforms and building geometry."""
    result=np.full(len(points),-np.inf)
    for name in scene.graph.nodes_geometry:
        t,key=scene.graph[name]
        mesh=scene.geometry[key]
        bounds=trimesh.transform_points(mesh.bounding_box.vertices,t)
        lo,hi=bounds.min(0),bounds.max(0)
        use=np.where(((points[:,[0,2]]>=lo[[0,2]])&(points[:,[0,2]]<=hi[[0,2]])).all(1)&
                     (lo[1]<=points[:,1])&(hi[1]>result))[0]
        if not len(use):
            continue
        surface=mesh.copy()
        surface.apply_transform(t)
        pos,rays,_=surface.ray.intersects_location(points[use],np.tile([0,-1,0],(len(use),1)),multiple_hits=False)
        if not len(rays):
            continue
        result[use[rays]]=np.maximum(result[use[rays]],pos[:,1])
    return result


def sampled_sole(p,levels,top):
    # Two aligned 5x5 grids share the same boundary; X then Z winds downward.
    xy=sole_grid(p)
    vertices=np.vstack([np.c_[xy[:,0],height,xy[:,1]] for height in
                        (levels-.002,np.full(25,top+.002))])
    faces=[]
    for i in range(4):
        for j in range(4):
            a=5*i+j
            for tri in ((a,a+5,a+6),(a,a+6,a+1)):
                faces.extend([tri,tuple(index+25 for index in reversed(tri))])
    ring=[0,5,10,15,20,21,22,23,24,19,14,9,4,3,2,1]
    for a,b in zip(ring,ring[1:]+ring[:1]):
        faces.extend([(b,a,a+25),(b,a+25,b+25)])
    return trimesh.Trimesh(vertices=vertices,faces=faces,process=False)


def sole_grid(p):
    corners=p[:,[0,2]]
    return np.array([corners[-1]+u*(corners[1]-corners[0])/2+v*(corners[3]-corners[0])/2
                     for u in np.linspace(-1,1,5) for v in np.linspace(-1,1,5)])


def run(base,contacts,out,sample_sole=False):
    m,q,s=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    origin=np.array(m["assembled_origin_east_up_south_m"])
    grid=Grid(m["bounds_wsen"])
    old=trimesh.load_scene(base/"campus.glb",process=False)
    feet=[]
    for seat in json.loads(contacts.read_bytes()):
        for side,(foot,gap) in enumerate(zip(seat["feet"],seat["gap_m"],strict=True)):
            if min(gap)>.05:
                xy=np.array(foot)
                top=seat["top"]-.51
                probes=np.c_[xy[:,0],np.full(len(xy),top-.002),xy[:,1]]
                feet.append((seat,side,probes))
    floors=first_surface(old,np.vstack([p for _,_,p in feet])-origin).reshape(-1,5)+origin[1]
    if sample_sole:
        probe_grid=[]
        for _,_,p in feet:
            xy=sole_grid(p)
            probe_grid.extend(np.c_[xy[:,0],np.full(len(xy),p[-1,1]),xy[:,1]])
        detail=first_surface(old,np.array(probe_grid)-origin).reshape(-1,25)+origin[1]
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    accepted=[];checks=[];camera=[];rows=[]
    for tile,row in zip(grid.tiles(),m["tiles"],strict=True):
        meshes=[]
        for index,((seat,side,p),floor) in enumerate(zip(feet,floors,strict=True)):
            if not tile.polygon.contains(Point(p[-1,0],p[-1,2])):
                continue
            top=seat["top"]-.51
            gap=top-floor
            rows.append(dict(ids=seat["ids"],side=side,gap_m=gap.tolist()))
            if not (.045<gap.min() and gap.max()<.25 and abs(floor[:4].mean()-floor[-1])<.02):
                continue
            # Inset 1 mm from each original leg side. End 2 mm inside its existing sole.
            solid=trimesh.creation.box(extents=[.098,1,.338])
            verts=solid.vertices.copy()
            angle=seat["angle"]
            rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            xy=verts[:,[0,2]]@rot.T+p[-1,[0,2]]
            near=np.linalg.norm(xy[:,None,:]-p[:4,[0,2]][None,:,:],axis=2).argmin(1)
            solid.vertices=np.c_[xy[:,0],np.where(verts[:,1]>0,top+.002,floor[near]-.004),xy[:,1]]
            if sample_sole:
                if not np.isfinite(detail[index]).all() or np.any(detail[index]>=top):
                    continue
                solid=sampled_sole(p,detail[index],top)
            assert solid.is_volume
            if not (solid.bounds[0,0]>=tile.bounds[0] and solid.bounds[1,0]<=tile.bounds[2]
                    and solid.bounds[0,2]>=tile.bounds[1] and solid.bounds[1,2]<=tile.bounds[3]):
                continue
            meshes.append(solid)
            center=p[-1,[0,2]]
            interior=center+.85*(p[:4,[0,2]]-center)
            checks.extend(np.c_[interior[:,0],np.full(4,top-.012),interior[:,1]])
            accepted.append(dict(ids=seat["ids"],side=side,clearance_m=gap.tolist()))
            if not camera:
                c=np.array([*seat["xy"]])
                for along,across,height in [(1.8,-2.2,1.3),(1.1,-1.7,.65)]:
                    eye=c+rot@np.array([along,across])
                    camera.append(dict(feature=seat["ids"][0],eye=([eye[0],top+height,eye[1]]-origin).tolist(),
                                       target=([c[0],top+.25,c[1]]-origin).tolist()))
        if meshes:
            mesh=trimesh.util.concatenate(meshes)
            mesh.apply_translation(-origin-row["translation_in_assembled_m"])
            mesh.visual.vertex_colors=linear_colors([[*PALETTE["metal"],255]])[0]
            node=tile.key+"_bench_foot_supports";path=out/row["glb"]
            raw=RoofAssembly(path.read_bytes())
            for target in raw,assembly:
                append_mesh(target,node,mesh,tile.key+"_ground")
            raw.write(path)
            n=len(mesh.faces)
            row.update(sha256=digest(path),meshes=row["meshes"]+1,triangles=row["triangles"]+n)
            q["mesh_count"]+=1;q["triangles"]+=n
            q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],n)
    assembly.write(out/"campus.glb")
    final=trimesh.load_scene(out/"campus.glb",process=False)
    probes=np.array(checks)-origin
    inside=np.zeros(len(probes),bool)
    for node in final.graph.nodes_geometry:
        if node.endswith("_bench_foot_supports"):
            t,k=final.graph[node];mesh=final.geometry[k].copy();mesh.apply_transform(t)
            inside|=mesh.contains(probes)
    assert inside.all()
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    report=dict(audited=rows,accepted=accepted,inside_probes=int(inside.sum()))
    s["bench_foot_supports"]=dict(accepted=accepted,assumptions="Continue the existing support to the first surface below its sole within 25 cm.")
    for name,obj in [('manifest',m),('sources',s),('quality',q),('bench-foot-grade',report),('cameras',camera)]:
        write_json(out/(name+'.json'),obj)
    verify(out)
    print(len(rows),len(accepted),inside.sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','contacts','out'):
        p.add_argument(name,type=Path)
    p.add_argument("--sample-sole",action="store_true")
    run(**vars(p.parse_args()))
