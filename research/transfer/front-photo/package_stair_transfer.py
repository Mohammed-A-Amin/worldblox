"""P184 first transfer fixture: replace a complete measured brick flight in both exports."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import shapely
import trimesh

from package import RoofAssembly, digest, verify, write_json
from setback_trial import set_mesh
from stair_transfer import read_heights, LAYERS


def run(base, experiment, out, pocket, localized=False, supported=False, continuous=False):
    fid="w224673580"
    node="r01_c03_brick_2"
    def load(name):
        return json.loads((base/(name+".json")).read_bytes())
    m,q,sources=[load(n) for n in ("manifest","quality","sources")]
    origin=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    pose,key=scene.graph[node]
    frame=trimesh.transformations.translation_matrix(origin)@pose
    original=scene.geometry[key].copy()
    generated=trimesh.load_scene(experiment/"candidate-stairs.glb",process=False)
    candidate=generated.geometry[generated.graph[fid][1]].copy()
    if supported:
        from stair_support import seat
        ground_node=node.rsplit("_",2)[0]+"_ground"
        ground_pose,ground_key=scene.graph[ground_node]
        ground=scene.geometry[ground_key].copy()
        ground.apply_transform(trimesh.transformations.translation_matrix(origin)@ground_pose)
        candidate=seat(candidate,ground,continuous)
    outline=shapely.convex_hull(shapely.MultiPoint(candidate.vertices[:,[0,2]])).buffer(.002)
    world=original.copy()
    world.apply_transform(frame)
    topology=original.copy()
    topology.merge_vertices()
    groups=trimesh.graph.connected_components(topology.face_adjacency,nodes=np.arange(len(original.faces)))
    remove=np.zeros(len(original.faces),dtype=bool)
    kept_area=0.
    for faces in groups:
        points=world.vertices[original.faces[faces].ravel()][:,[0,2]]
        hull=shapely.MultiPoint(points).convex_hull
        area=hull.intersection(outline).area
        if area<.01:
            continue
        if area<.98*hull.area:
            raise ValueError("Replacement boundary intersects another brick component")
        remove[faces]=True
        kept_area+=area
    if abs(kept_area-outline.area)>.03*outline.area:
        raise ValueError("Existing tread footprints do not cover the candidate")
    old_count=int(remove.sum())
    color=np.median(original.visual.vertex_colors[original.faces[remove].ravel()],axis=0)
    candidate.visual.vertex_colors=color.astype(np.uint8)
    candidate.apply_transform(np.linalg.inv(frame))
    original.update_faces(~remove)
    original.remove_unreferenced_vertices()
    result=trimesh.util.concatenate([original,candidate])
    tile,=[t for t in m["tiles"] if node.startswith(t["id"]+"_")]
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log","cameras.json"))
    changes={node:result}
    if pocket:
        from stair_pocket import replacements
        changes.update(replacements(scene,generated.geometry[generated.graph[fid][1]],origin,tile["id"],localized))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        for key,mesh in changes.items():
            prim,=raw.tree["meshes"][raw.nodes[key]["mesh"]]["primitives"]
            normal=prim["attributes"].pop("NORMAL",None)
            textured=prim["attributes"].pop("TEXCOORD_0",None)
            if textured is not None:
                prim["attributes"]["COLOR_0"]=0
            set_mesh(raw,key,mesh)
            if textured is not None:
                del prim["attributes"]["COLOR_0"]
                uv=mesh.metadata["uv"].copy()
                uv[:,1]=1-uv[:,1]  # Trimesh uses the opposite image origin.
                raw._append_vec3(prim,"TEXCOORD_0",uv)
                raw.tree["accessors"][prim["attributes"]["TEXCOORD_0"]]["type"]="VEC2"
            if normal is not None:
                raw._append_vec3(prim,"NORMAL",mesh.vertex_normals)
        raw.write(path)
    delta=sum(len(mesh.faces)-len(scene.geometry[scene.graph[key][1]].faces) for key,mesh in changes.items())
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+delta)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=delta
    q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],*(len(mesh.faces) for mesh in changes.values()))
    sources["transferred_stair"]=dict(id=fid,old_faces=old_count,new_faces=len(candidate.faces),
        selection="sole flight retained by unconstrained transfer; counted fit used for replacement")
    points=np.load(".cache/flight-transfer/"+fid+"-reference.npy")
    grade={}
    for name,folder in (("before",base),("after",out)):
        top=read_heights(folder,points[:,:2],LAYERS)
        grade[name]=float(np.mean(abs(top-points[:,2])))
    c=generated.geometry[generated.graph[fid][1]]
    treads=sorted(c.split(only_watertight=False),key=lambda mesh:mesh.bounds[1,1])
    low,high=treads[0].centroid[[0,2]],treads[-1].centroid[[0,2]]
    uphill=(high-low)/np.linalg.norm(high-low)
    eye=low-2.8*uphill+.6*uphill[::-1]*[-1,1]
    y=read_heights(base,eye[None,:],LAYERS)[0]+1.65
    target=(low+high)/2
    camera=dict(eye=([eye[0],y,eye[1]]-origin).tolist(),
                target=([target[0],np.median(c.vertices[:,1]),target[1]]-origin).tolist())
    cameras=[camera]
    if continuous:
        side_eye=target-uphill*2.5+uphill[::-1]*[-1,1]*4
        side_y=read_heights(base,side_eye[None,:],LAYERS)[0]+1.65
        cameras.append(dict(eye=([side_eye[0],side_y,side_eye[1]]-origin).tolist(),target=camera["target"]))
    for name,obj in (("manifest",m),("sources",sources),("quality",q),("cameras",cameras),("transfer-grade",grade)):
        write_json(out/(name+".json"),obj)
    verify(out)
    print(grade,delta,"triangle delta")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","experiment","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--pocket",action="store_true")
    parser.add_argument("--localized",action="store_true")
    parser.add_argument("--supported",action="store_true")
    parser.add_argument("--continuous",action="store_true")
    args=parser.parse_args()
    if (args.continuous and not args.supported) or (args.localized and not args.pocket):
        parser.error("--continuous requires --supported and --localized requires --pocket")
    run(args.base,args.experiment,args.out,args.pocket,args.localized,args.supported,args.continuous)
