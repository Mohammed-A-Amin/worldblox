"""Replay the candidate over actual packed native geometry and re-read its collision payload."""

import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from benchmark_native import geometry_columns, load_place, once, read
from build_pilot import package
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

from ground_photo_bancroft_entrance import (TILE, WALKS, FRAME, pose_for, replay_bancroft_entrance, profile_pieces,
                                             UPPER, APRON_EDGE, CONNECTOR_END, CONNECTOR_DEPTH, SOURCES)

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"refined"
CANDIDATE = HERE/"native-probe"


def decode(folder, origin, pose):
    payload, _, blobs, _, _ = load_place(once(folder))
    local = trimesh.Scene()
    walkable = []
    good = []
    for node in payload["meshes"]:
        name = node["node"]
        if not name.startswith(TILE):
            continue
        role = name.removeprefix(TILE+"_").split("_",1)[0]
        if role not in WALKS | {"metal","limestone","handrails"}:
            continue
        position, normals, uv, *colors = geometry_columns(node,blobs[node["key"]])
        world = (position+node["center"])*payload["metersPerStud"]
        xz = trimesh.transform_points(world.reshape(-1,3), np.linalg.inv(pose)).reshape(world.shape)[:,:,[0,2]]
        keep = ((xz.max(axis=1) >= [21,-.6]) & (xz.min(axis=1) <= [60,10])).all(axis=1)
        if not keep.any():
            continue
        verts = world[keep].reshape(-1,3)
        m = trimesh.Trimesh(verts,np.arange(len(verts)).reshape(-1,3),process=False)
        if colors:
            m.visual.vertex_colors = colors[0][keep].reshape(-1,4)
        else:
            m.visual = TextureVisuals(uv=uv[keep].reshape(-1,2),material=PBRMaterial())
        key = f"{name}_chunk_{node['chunk']:03}"
        local.add_geometry(m,node_name=key,geom_name=key)
        if node.get("walkable"):
            walkable.append(m)
            if "bancroft" in name:
                good.append(name)
    return local,trimesh.util.concatenate(walkable),sorted(set(good))


def metric(mesh, points, pose, origin):
    xyz = trimesh.transform_points(np.c_[points[:,0],np.zeros(len(points)),points[:,1]],pose)
    return mesh_heights(mesh,xyz[:,[0,2]])+origin[1]


def raw_holdout():
    raw = np.load(HERE/"old-points.npy")
    raw = raw[(raw[:,0]>25.56)&(raw[:,0]<29.20)&(raw[:,1]>1.4)&(raw[:,1]<8.35)
              &(raw[:,2]>93.9)&(raw[:,2]<95.5)&(raw[:,3]==raw[:,4])]
    return raw


def main():
    meta=read(OLD/"Rebuilt/geometry/manifest.json")
    origin=np.array(meta["assembled_origin_east_up_south_m"])
    pose=pose_for(FRAME,origin)
    map_source=read(OLD/"Rebuilt/geometry/sources.json")["map"]
    scene,before,_=decode(OLD,origin,pose)
    assert len(scene.geometry)
    print("Existing chunks",sorted(scene.geometry),flush=True)
    try:
        replay_bancroft_entrance(scene,origin,{"responses_sha256":{}})
    except ValueError as error:
        assert "frozen P516" in str(error)
    else:
        raise AssertionError("Unrelated map snapshot was accepted")
    fitted=replay_bancroft_entrance(scene,origin,map_source)
    print(json.dumps(fitted),flush=True)
    out = CANDIDATE/"Roblox Studio"
    out.mkdir(parents=True,exist_ok=True)
    package(scene,"Bancroft Entrance Survey Probe",out,{},[],[dict(eye=[0,10,0],target=[0,0,0])],"entrance probe",
            walkable_nodes=fitted["walkable_nodes"],overview_only=True)
    packed_scene,packed,marked=decode(CANDIDATE,origin,pose)
    assert marked==fitted["walkable_nodes"]
    sample=[]
    for s0,s1,d0,d1,y in profile_pieces():
        ds=np.linspace(d0+.04,d1-.04,13)
        for s in np.linspace(s0+.075,s1-.075,31):
            sample.extend((s,d,y) for d in ds if d<7.0)
    sample=np.array(sample)
    new=metric(packed,sample[:,:2],pose,origin)
    expected=sample[:,2]
    assert np.isfinite(new).all()
    # The far-end matched ramp begins after the final stone riser.
    active=sample[:,1]<=6.68
    assert np.max(abs(new[active]-expected[active]))<.003
    obs=raw_holdout()
    errors = {}
    for name,mesh in (("before",before),("replay",packed)):
        error=abs(metric(mesh,obs[:,:2],pose,origin)-obs[:,2])
        errors[name]=dict(probe_count=len(error),hits=int(np.isfinite(error).sum()),
                mean_abs_m=float(np.nanmean(error)),median_abs_m=float(np.nanmedian(error)),
                within_15cm=int((error<=.15).sum()))
    levels=np.array([r[4] for r in profile_pieces()])
    depths=np.array([r[2] for r in profile_pieces()[1:]])
    grades=np.c_[np.full(len(depths)*2,27.2), (depths[:,None]+np.array([-.012,.012])).ravel()]
    rises=abs(np.diff(metric(packed, grades, pose, origin).reshape(-1,2),axis=1)).ravel()
    assert np.allclose(abs(np.diff(levels)),rises,atol=.002)
    after_max=abs(np.diff(metric(packed, np.array([[27.385,APRON_EDGE-.016],[27.385,APRON_EDGE+.016]]),pose,origin)))[0]
    assert after_max<.07
    rail_meshes = [mesh for key,mesh in packed_scene.geometry.items() if "handrails_bancroft" in key]
    assert len(rail_meshes)
    rails=trimesh.util.concatenate(rail_meshes)
    depth = np.linspace(2.45,4.96,71)
    rail_points = np.concatenate([np.c_[np.full(len(depth),s),depth] for s in (25.47,27.385,29.30)])
    rail_clearance = metric(rails,rail_points,pose,origin)-metric(packed,rail_points,pose,origin)
    assert np.isfinite(rail_clearance).all() and np.min(rail_clearance)>.77 and np.max(rail_clearance)<1.08
    lane_points = np.concatenate([np.c_[np.full(len(depth),s),depth] for s in (26.42,28.34)])
    assert np.isnan(metric(rails,lane_points,pose,origin)).all()
    path_s = np.linspace(28.4,CONNECTOR_END+.24,230)
    path_probes = np.concatenate([np.c_[path_s, np.full(len(path_s),d)]
                                  for d in np.linspace(CONNECTOR_DEPTH[0]+.12,CONNECTOR_DEPTH[1]-.11,5)])
    path_heights = metric(packed,path_probes,pose,origin).reshape(5,-1)
    before_path = metric(before,path_probes,pose,origin).reshape(5,-1)
    assert np.isfinite(path_heights).all()
    max_path_increment = float(abs(np.diff(path_heights,axis=1)).max())
    assert max_path_increment < .055
    path_center = np.c_[path_s,np.full(len(path_s),1.09)]
    centerline_grade = abs(np.diff(metric(packed,path_center,pose,origin)[:-8]))/np.diff(path_s[:-8])
    assert centerline_grade.max() < .084
    results={"replay":fitted,"packed_walkable_nodes":marked,"held_out_2018":errors,
             "no_burial_tread_probes":int(active.sum()),
             "rail_clearance_m":[float(np.min(rail_clearance)),float(np.max(rail_clearance))],
             "clear_lane_probe_count":len(lane_points),
             "side_route":{"probe_count":len(path_probes),"new_max_half_dm_increment_m":max_path_increment,
                           "before_max_half_dm_increment_m":float(abs(np.diff(before_path,axis=1)).max()),
                           "new_centerline_max_running_grade":float(centerline_grade.max())},"riser_heights_m":rises.tolist(),
             "lower_apron_to_plaza_seam_m":after_max,
             "sources":{"new_LAS":"CA_AlamedaCo_3_2021","older_LAS":"USGS_LPC_CA_NoCAL_Wildfires_B5b_2018",
                       "ground_photo":SOURCES["ground_photograph"],
                       "full_facade_photograph":SOURCES["full_facade_photograph"],
                       "source_images":["bancroft-bci.jpg","bancroft-taylor.jpg","bancroft-east.jpg"],
                       "mapped_stair":"w1033736261","threshold_wall_edge":"w24024508-e0001"}}
    (HERE/"validation.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    main()
