"""Check archived upper Zellerbach relief against actual native exterior support."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once
from worldblox.experiment import mesh_heights
from survey_screen import A, U, N, L

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent
NATIVE=Path("build/berkeley-campus-detail/ground-photo-campus-v2")
FEATURE="w24025430"
WALL="r04_c03_w24025430_0_0_0_building-wall-finish"
HOST=WALL.removesuffix("-wall-finish")
CUTOFF=83.25
ARCHIVE=SOURCE/"zellerbach-east.glb"


def wall_pose(origin):
    # Assembly [east,up,south] → [station,elevation,outward].
    shift=np.asarray(origin)[[0,2]]-A
    return np.array([[U[0],0,U[1],U@shift],[0,1,0,origin[1]],[N[0],0,N[1],N@shift],[0,0,0,1]])


def triangle_mesh(corners):
    return trimesh.Trimesh(corners.reshape(-1,3),np.arange(corners.size//3).reshape(-1,3),process=False)


def decode():
    origin=np.array(json.loads((NATIVE/"Rebuilt/geometry/manifest.json").read_text())[
        "assembled_origin_east_up_south_m"])
    pose=wall_pose(origin)
    payload,recipe,blobs,_,_=load_place(once(NATIVE))
    placements=[p for p in recipe["modules"] if p["feature"]==FEATURE and p["wall"]==FEATURE+"-0-0"]
    kits={item["kit"] for item in placements}
    used={}
    walk=[]
    for row in payload["meshes"]:
        key=row["node"]
        if key.startswith("Kit-") and key[4:] in kits:
            vertices=geometry_columns(row,blobs[row["key"]])[0]
            used.setdefault(key,[]).append(triangle_mesh((vertices+row["center"])*payload["metersPerStud"]))
        if FEATURE not in key and (not key.startswith(("r04_c02_","r04_c03_","r04_c04_","r05_c03_","r05_c04_")) or not row["walkable"]):
            continue
        vertices=geometry_columns(row,blobs[row["key"]])[0]
        pts=(vertices+row["center"])*payload["metersPerStud"]
        body=triangle_mesh(pts).apply_transform(pose)
        if FEATURE in key:
            used.setdefault(key,[]).append(body)
        if row["walkable"] and FEATURE not in key and not key.endswith("_building"):
            verts=body.triangles
            boxes=verts[:,:,[0,2]]
            keep=((boxes.max(axis=1)>[-2,-1])&(boxes.min(axis=1)<[L+2,7])).all(axis=1)
            if keep.any():
                walk.append(triangle_mesh(verts[keep]))
    return origin,pose,{key:trimesh.util.concatenate(items) for key,items in used.items()},placements,trimesh.util.concatenate(walk)


def archive_parts(pose):
    scene=trimesh.load_scene(ARCHIVE,process=False)
    visible={}
    for node in scene.graph.nodes_geometry:
        role=node.removeprefix(f"r04_c03_{FEATURE}_east_")
        if role not in {"concrete","metal","rail","upper_glass"}:
            continue
        matrix,key=scene.graph[node]
        original=scene.geometry[key].copy().apply_transform(matrix @ np.eye(4)).apply_transform(pose)
        solids=original.triangles.reshape(-1,12,3,3)
        rgba=original.visual.vertex_colors[original.faces].reshape(-1,12,3,4)
        kept=[]
        for xyz,color in zip(solids,rgba):
            lo,hi=xyz.min(axis=(0,1)),xyz.max(axis=(0,1))
            if hi[1]<=CUTOFF+.015:
                continue
            if role=="metal" and lo[1]<CUTOFF-.001:
                continue
            if lo[1]<CUTOFF-.002 and not (role=="concrete" and (lo[1]>83.19 or hi[1]>90)):
                raise ValueError(f"Unexpected low component {role}: {lo} {hi}")
            if role=="concrete" and lo[1]<83.19:
                xyz=xyz.copy()
                xyz[:,:,1]=np.maximum(xyz[:,:,1],CUTOFF)
            body=triangle_mesh(xyz)
            body.visual.vertex_colors=color.reshape(-1,4)
            body.merge_vertices(merge_norm=True)
            if not body.is_volume:
                raise ValueError(f"Unexpected open upper Zellerbach {role} component {lo} {hi}")
            kept.append(body)
        visible[role]=trimesh.util.concatenate(kept)
    return visible


def stock_treatment(meshes,placements,pose):
    dropped=[]
    kept=[]
    crossing=[]
    for p in placements:
        local=meshes["Kit-"+p["kit"]].copy()
        dx,dz=p["along"]
        mat=np.array([[dx,0,-dz,0],[0,1,0,0],[dz,0,dx,0],[0,0,0,1]])
        size=np.diag([p.get(k,1) for k in ("widthScale","heightScale","depthScale")]+[1.0])
        translation=trimesh.transformations.translation_matrix(p["xyz"])
        local.apply_transform(pose@translation@mat@size)
        lo,hi=local.bounds
        desc={"id":p["id"],"kit":p["kit"],"bounds_wall_frame_m":local.bounds.round(6).tolist()}
        if lo[1]>=CUTOFF-.001:
            dropped.append(desc)
        elif hi[1]>CUTOFF+.001:
            crossing.append(desc)
        else:
            kept.append(desc)
    return dropped,kept,crossing


def main():
    origin,pose,meshes,placements,walk=decode()
    visible=archive_parts(pose)
    dropped,kept,crossing=stock_treatment(meshes,placements,pose)
    sample=np.array([[s,d] for s in np.arange(.10,L,.12) for d in np.arange(.025,2.22,.065)])
    ground=mesh_heights(walk,sample)
    close=trimesh.util.concatenate(list(visible.values()))
    # Reflection makes underside normals upward so vertical probes select the lowest new surface.
    reflected=close.copy().apply_transform(np.diag([1,-1,1,1]))
    underside=-mesh_heights(reflected,sample)
    eligible=np.isfinite(ground)&np.isfinite(underside)
    clearance=underside[eligible]-ground[eligible]
    y_min = [float(v.bounds[0,1]) for v in visible.values()]
    proxy=meshes["Collision-"+HOST]
    existing_detail={key:int(len(mesh.faces)) for key,mesh in meshes.items() if key.endswith(("_mapped_doors","_surveyed_wall_bands"))}
    evidence={"source_asset_sha256":sha256(ARCHIVE.read_bytes()).hexdigest(),"native_origin_m":origin.tolist(),
              "candidate_roles":{key:{"faces":len(v.faces),"bounds_wall_m":v.bounds.tolist()} for key,v in visible.items()},
              "placements_to_suppress":dropped,"lower_placements_kept":kept,"cutoff_crossing_placements":crossing,
              "existing_baked_detail":existing_detail,"walking_samples":int(np.isfinite(ground).sum()),
              "projected_overlap_with_walking_samples":int(eligible.sum()),"min_visual_overhead_clearance_m":float(clearance.min()),
              "where_minimum_clearance_m":sample[eligible][clearance.argmin()].tolist(),
              "clearance_under_2m":int((clearance<2).sum()),
              "min_patch_y_m":min(y_min),"native_proxy_bounds_wall_m":proxy.bounds.tolist()}
    (HERE/"upper-assessment.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    print(json.dumps(evidence,indent=2,allow_nan=False))
    if crossing:
        raise ValueError("Stock kit crosses candidate vertical bound")
    if clearance.min()<2.0:
        raise ValueError("New visual relief would reduce walking clearance below 2 m")
    scene=trimesh.Scene()
    to_assembly=np.linalg.inv(pose)
    for role,body in visible.items():
        label="cast_wall" if role=="concrete" else role
        node=f"r04_c03_zellerbach_upper_{label}_building-wall-finish"
        scene.add_geometry(body.copy().apply_transform(to_assembly),node_name=node,geom_name=node)
    scene.export(HERE/"zellerbach-upper.glb")


if __name__=="__main__":
    main()
