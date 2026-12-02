"""Package selected, single-tile measured decks and grade the final composed walking surface."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import shapely
import trimesh
from anchor_trial import LAYERS
from discover import connections,local_arms,read_heights
from deck import clipped_deck,fit,ribbon
from shapely.geometry import LineString, MultiPoint
from trial import digest
from worldblox.export import write_json,MAX_TRIANGLES,PALETTE
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parent.parent/"world-feature-inventory"))
from package_hedges import RoofAssembly,set_mesh,append_mesh


def run(base,cache,out,landings=False):
    grid,net,ways,joins=connections(base,Path(".cache/osm"))
    decisions=json.loads((cache/"anchored.json").read_bytes())
    manifest=json.loads((base/"manifest.json").read_bytes())
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    groups=defaultdict(list);report={};cameras=[]
    for fid,r in decisions.items():
        if r["decision"]!="eligible":continue
        feature=net[fid]
        tiles=[t for t in manifest["tiles"] if shapely.box(*t["bounds_east_south_m"]).covers(feature.geometry)]
        if len(tiles)!=1:
            report[fid]={"status":"crosses tile seam"};continue
        owner=tiles[0]["id"]
        nodes=[n for n in scene.graph.nodes_geometry if n.startswith(owner+"_"+feature.material+"_")]
        if len(nodes)!=1:
            report[fid]={"status":"ambiguous material batch"};continue
        groups[owner,nodes[0]].append(fid)
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png","cameras.json"))
    raw=RoofAssembly((base/"campus.glb").read_bytes())
    total_delta=0;landings_to_place=[]
    for (owner,node),ids in groups.items():
        tile,=[t for t in manifest["tiles"] if t["id"]==owner]
        transform,key=scene.graph[node];offset=origin+transform[:3,3]
        original=scene.geometry[key].copy();mesh=original.copy();mesh.apply_translation(offset)
        parts=list(mesh.split(only_watertight=False));done=False;extra=[]
        for fid in ids:
            f=net[fid];p=f.geometry.buffer(.02)
            hits=[i for i,part in enumerate(parts) if shapely.intersects_xy(p,part.vertices[:,0],part.vertices[:,2]).all()
                  and abs(abs(part.volume)/f.geometry.area-.18)<.005]
            if len(hits)!=1:
                report[fid]={"status":"could not identify original deck solid"};continue
            profile=np.load(cache/(fid+"-anchored.npz"));st,h=profile["station"],profile["height"]
            if landings:
                arms=[local_arms(fid,i,net,ways,joins) for i in (0,-1)]
                if any(len(side)!=1 for side in arms):
                    report[fid]={"status":"multiple access paths"};continue
                (left_id,left),=arms[0];(right_id,right),=arms[1]
                joint=LineString([*list(left.coords)[::-1],*list(f.centerline.coords)[1:],*list(right.coords)[1:]])
                primary=np.load(cache/(fid+"-0.npy"))
                ends=np.array([joint.coords[0],joint.coords[-1]])
                anchor=read_heights(base,ends,LAYERS)
                s_joint,h_joint=fit(joint,primary,anchors=anchor)
                h=np.interp(left.length+st,s_joint,h_joint)
                for end,(aid,arm) in enumerate(((left_id,left),(right_id,right))):
                    feature=net[aid]
                    sa=np.linspace(0,arm.length,max(3,int(np.ceil(arm.length/.20))+1))
                    xy=shapely.get_coordinates(shapely.line_interpolate_point(arm,sa))
                    old=read_heights(base,xy,LAYERS)
                    # The old deck can cover the shared point. Use the approach-side
                    # elevation at the first interior station to diagnose the join.
                    old[0]=old[1]
                    dest=left.length-sa if end==0 else left.length+f.centerline.length+sa
                    observed=np.interp(dest,s_joint,h_joint)
                    weight=np.minimum(1.,(arm.length-sa)/1.25)
                    surface=np.maximum(old,old+weight*(observed-old))
                    expected=h[0 if end==0 else -1]
                    if old[0]>expected+.08:
                        # Preserve existing ground at the landing and blend into the deck.
                        fraction=np.maximum(0,1-(st if end==0 else st[-1]-st)/1.25)
                        h+=fraction*(old[0]-expected)
                        expected=old[0]
                    surface[0]=expected
                    raise_approach=np.max(surface-old)>=.035
                    width=feature.geometry.area/feature.centerline.length
                    landing=ribbon(arm,sa,surface,width)
                    # On a bend the square ends of the deck and landing leave a
                    # triangular gap at the outside rail. Close both wedge ends.
                    corner=np.array(arm.coords[0])
                    ext=np.array(arm.interpolate(.06).coords[0])-corner
                    inner=np.array(f.centerline.interpolate(.06 if end==0 else f.centerline.length-.06).coords[0])-corner
                    corners=[]
                    for v,half in ((ext,width/2),(inner,f.geometry.area/f.centerline.length/2)):
                        side=v[::-1]*[-1,1]/np.linalg.norm(v)
                        corners.extend((corner+v+side*half,corner+v-side*half))
                    hull=MultiPoint(corners).convex_hull
                    cap=trimesh.creation.extrude_polygon(hull,height=.12)
                    cap.apply_transform([[1,0,0,0],[0,0,1,expected-.122],[0,1,0,0],[0,0,0,1]])
                    landing=trimesh.boolean.union([landing,cap],engine="manifold") if raise_approach else cap
                    color=np.array(PALETTE[feature.material])/255.
                    linear=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
                    landing.visual.vertex_colors=[*np.rint(linear*255).astype(np.uint8),255]
                    extra.append(("_landing_"+feature.material+"_"+fid+"_"+str(end),landing))
            new=clipped_deck(f,st,h)
            new.visual.vertex_colors=parts[hits[0]].visual.vertex_colors[0]
            parts[hits[0]]=new;done=True
            row=report[fid]=dict(status="packaged",material=f.material,length_m=f.centerline.length)
            line=f.centerline
            xy=shapely.get_coordinates(shapely.line_interpolate_point(line,st))
            vec=xy[-1]-xy[0];vec/=np.linalg.norm(vec)
            eye=xy[0]-2.2*vec
            cam=dict(eye=([eye[0],h[0]+1.65,eye[1]]-origin).tolist(),
                     target=([xy[-1,0],h[-1]+.15,xy[-1,1]]-origin).tolist())
            cameras.append(cam)
        if done:
            mesh=trimesh.util.concatenate(parts);mesh.apply_translation(-offset)
            if not mesh.is_volume or len(mesh.faces)>MAX_TRIANGLES:raise ValueError(node)
            local=RoofAssembly((out/tile["glb"]).read_bytes())
            for target in (raw,local):
                prim,=target.tree["meshes"][target.nodes[node]["mesh"]]["primitives"]
                normals=prim["attributes"].pop("NORMAL",None)
                set_mesh(target,node,mesh)
                if normals is not None:target._append_vec3(prim,"NORMAL",mesh.vertex_normals)
            landings_to_place.extend(extra)
            local.write(out/tile["glb"]);delta=len(mesh.faces)-len(original.faces)
            total_delta+=delta;tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+delta)
    for suffix,landing in landings_to_place:
        lo,hi=landing.bounds[:,[0,2]]
        for tile in manifest["tiles"]:
            w,n,e,s=tile["bounds_east_south_m"]
            if hi[0]<=w or lo[0]>=e or hi[1]<=n or lo[1]>=s:continue
            part=landing.copy()
            if lo[0]<w or hi[0]>e or lo[1]<n or hi[1]>s:
                for axis,value,sign in ((0,w,1),(0,e,-1),(2,n,1),(2,s,-1)):
                    xyz=np.eye(3)[axis]
                    part=part.slice_plane(xyz*value,xyz*sign,cap=True)
                    if not len(part.faces):break
                if not len(part.faces):continue
                part.merge_vertices()
                part.visual.vertex_colors=landing.visual.vertex_colors[0]
            if not part.is_volume:raise ValueError("Invalid landing piece")
            part.apply_translation(-origin-np.array(tile["translation_in_assembled_m"]))
            name=tile["id"]+suffix
            local=RoofAssembly((out/tile["glb"]).read_bytes())
            for target in (raw,local):append_mesh(target,name,part,tile["id"]+"_ground")
            local.write(out/tile["glb"])
            tile.update(meshes=tile["meshes"]+1,triangles=tile["triangles"]+len(part.faces),sha256=digest(out/tile["glb"]))
            total_delta+=len(part.faces)
    raw.write(out/"campus.glb");manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    write_json(out/"manifest.json",manifest)
    quality=json.loads((base/"quality.json").read_bytes());quality["triangles"]+=total_delta;quality["mesh_count"]=sum(t["meshes"] for t in manifest["tiles"])
    write_json(out/"quality.json",quality)
    sources=json.loads((base/"sources.json").read_bytes());sources["automatic_decks"]=dict(decisions=digest(cache/"anchored.json"),
        base=digest(base/"campus.glb"),programs={f:digest(Path(__file__).with_name(f)) for f in ("deck.py","discover.py","anchor_trial.py","auto_package.py")})
    write_json(out/"sources.json",sources);verify(out)
    for fid,row in report.items():
        if row["status"]!="packaged":continue
        f=net[fid];line=f.centerline;profile=np.load(cache/(fid+"-anchored.npz"));st,h=profile["station"],profile["height"]
        xy=shapely.get_coordinates(shapely.line_interpolate_point(line,st))
        tang=np.gradient(xy,axis=0);normal=tang[:,::-1]*[-1,1]/np.linalg.norm(tang,axis=1)[:,None]
        lanes=np.vstack([xy+side*normal for side in (-.45,0,.45)])
        reference_cloud=np.load(cache/(fid+"-1.npy"))
        _,ref=fit(line,reference_cloud,anchors=decisions[fid]["anchors_m"])
        for label,folder in (("before",base),("after",out)):
            top=read_heights(folder,lanes,LAYERS).reshape(3,-1)
            row[label+"_center_mae_m"]=float(np.nanmean(abs(top[1]-ref)))
            row[label+"_probes_over_fitted_deck_by_10cm"]=int((top>h+.10).sum())
            row[label+"_finite_probes"]=int(np.isfinite(top).sum())
            row[label+"_max_join_step_m"]=[]
            for i in (0,-1):
                arms=local_arms(fid,i,net,ways,joins)
                outside=np.array([arm.interpolate(.15).coords[0] for _,arm in arms])
                inside=line.interpolate(.15 if i==0 else line.length-.15)
                z=read_heights(folder,np.vstack((inside.coords[0],outside)),LAYERS)
                row[label+"_max_join_step_m"].append(float(np.max(abs(z[1:]-z[0]))))
    write_json(out/"auto-bridge-grade.json",report);write_json(out/"cameras.json",cameras);print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","cache","out"):p.add_argument(k,type=Path)
    p.add_argument("--landings",action="store_true")
    run(**vars(p.parse_args()))
