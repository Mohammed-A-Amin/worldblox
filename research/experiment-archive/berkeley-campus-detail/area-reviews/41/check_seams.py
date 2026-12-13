"""Check backing transitions and retained stock kit occlusion at both Evans exposures."""

import json
import numpy as np
import trimesh

from benchmark_native import load_place, geometry_columns, once
from inspect_evans import ROOT, HERE, NATIVE, ARCHIVE
from native_evans_photo_replay import (CONTROLS, HOST, WALL, COLLISION, PATCH_PREFIX, read_archive, triangles_mesh,
                                      evans_photo_stock_ids)
from worldblox.experiment import mesh_heights


def front_matrix(placement):
    dx,dz = placement["along"]
    scale = [placement.get(k, 1) for k in ("widthScale","heightScale","depthScale")]
    return np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]]) * scale


def mesh_groups(place, origin):
    manifest, modules, buffers, _,_=load_place(place)
    kept = {}
    for part in manifest["meshes"]:
        name=part["node"]
        if (name in {WALL,COLLISION} or name.startswith(PATCH_PREFIX) or name.startswith("Kit-")):
            corners=geometry_columns(part,buffers[part["key"]])[0]
            pos=(corners+part["center"])*manifest["metersPerStud"]
            if not name.startswith("Kit-"):
                pos+=origin
            kept.setdefault(name,[]).append(pos)
    return {k:np.concatenate(v) for k,v in kept.items()},modules["modules"]


def main():
    geometry_manifest=NATIVE/"Rebuilt/geometry/manifest.json"
    origin=np.array(json.loads(geometry_manifest.read_bytes())["assembled_origin_east_up_south_m"])
    controls=json.loads(CONTROLS.read_bytes())
    native,placements=mesh_groups(once(NATIVE),origin)
    fitted,_=mesh_groups(once(HERE/"tracked-native-probe"),origin)
    archive=read_archive(ARCHIVE,controls)
    new=[triangles_mesh(t) for k,t in fitted.items() if k!=COLLISION and not k.startswith("Kit-")]
    removed=evans_photo_stock_ids(placements,origin)
    old_front=triangles_mesh(native[WALL])
    native_proxy=triangles_mesh(native[COLLISION])
    modules={}
    for item in placements:
        if item.get("feature")!="r6411209":
            continue
        name=f'Kit-{item["kit"]}'
        module = native[name] @ front_matrix(item).T + np.asarray(item["xyz"])+origin
        modules[item["id"]]=triangles_mesh(module)
    evidence={}
    for view,ctl in controls["views"].items():
        pose=np.asarray(ctl["from_world_to_wall"])
        pane_frames=np.array(ctl["window_depth_probes_m"])
        depth=mesh_heights(trimesh.util.concatenate(new).apply_transform(pose),pane_frames[:,:2])
        retained=[part.copy().apply_transform(pose) for name,part in modules.items() if name not in removed]
        retained_depth=mesh_heights(trimesh.util.concatenate(retained),pane_frames[:,:2])
        errors=abs(np.fmax(depth,retained_depth)-pane_frames[:,2])
        boundary=[]
        around=[]
        for lo,hi in np.asarray(ctl["clip_boxes_m"]):
            s0,_,z0=lo
            s1,_,z1=hi
            ring=np.array([[s0,z0],[s1,z0],[s1,z1],[s0,z1]])
            offsets=np.array([[0,-1],[1,0],[0,1],[-1,0]])*.014
            for a,b,off in zip(ring,np.roll(ring,-1,axis=0),offsets):
                samples=a+np.linspace(.012,.988,1+int(np.linalg.norm(b-a)/.135))[:,None]*(b-a)
                boundary.extend(samples)
                around.append(samples+off)
        native_wall=native_proxy.copy().apply_transform(pose)
        old=archive[HOST].copy().apply_transform(pose)
        boundary=np.array(boundary)
        d0=mesh_heights(native_wall,boundary)
        d1=mesh_heights(old,boundary)
        delta=d0-d1
        assert np.isfinite(delta).all() and min(d0.min(),d1.min())>.48
        surround=np.concatenate(around)
        baseline=mesh_heights(old_front.copy().apply_transform(pose),surround)
        finished=mesh_heights(trimesh.util.concatenate(new).apply_transform(pose),surround)
        before_visible=baseline>.48
        regression=before_visible&((~np.isfinite(finished))|(finished<.48))
        evidence[view]={"paired_seam_samples":len(delta),"depth_bridge_min_max_m":[float(delta.min()),float(delta.max())],
                        "new_visible_surface_lost_outside_seam":int(regression.sum()),
                        "retained_kit_occlusions":int((errors>.002).sum()),
                        "opening_checks":len(errors)}
    (HERE/"seam-validation.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
