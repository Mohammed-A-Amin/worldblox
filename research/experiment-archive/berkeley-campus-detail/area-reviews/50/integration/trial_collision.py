"""Prototype closed geometry and dense protected exterior walk checks for Campbell."""
from pathlib import Path
import json

import numpy as np
import trimesh

from check_host import HERE, SOURCE, HOST, WALL, fixture, patch_for, mesh_of
from worldblox.experiment import mesh_heights


def slot_parts(mesh, low, high):
    """Partition the complement into slabs that cannot convex-fill the aperture."""
    working = mesh.bounds.copy()+np.array([-.02,.02])[:,None]
    parts={}
    for axis in (2,0,1):
        for side in (0,1):
            limits=working.copy()
            if side==0:
                limits[1,axis]=min(limits[1,axis],low[axis])
            else:
                limits[0,axis]=max(limits[0,axis],high[axis])
            width=np.diff(limits,axis=0).ravel()
            if (width<=.0001).any():
                continue
            body=trimesh.creation.box(bounds=limits)
            cut=trimesh.boolean.intersection([mesh,body],engine="manifold")
            if len(cut.faces):
                if not cut.is_volume:
                    raise ValueError(f"Open collision fragment at {axis},{side}")
                boundary=(low if side==0 else high)[axis]
                score=(cut.vertices[:,axis]-boundary)*(1 if side==0 else -1)
                if score.max()>.001:
                    raise ValueError("Collision fragment protrudes into its own protected lane")
                parts[axis,side]=cut
        working[0,axis]=max(working[0,axis],low[axis])
        working[1,axis]=min(working[1,axis],high[axis])
        if (np.diff(working,axis=0)<=.0001).any():
            break
    if not parts or sum(p.volume for p in parts.values())>mesh.volume+.01:
        raise ValueError("Bad collision volume partition")
    return list(parts.values())


def front(mesh, xy):
    return mesh_heights(mesh.copy().apply_transform(np.eye(4)[[0,2,1,3],:]),xy)


def fit_collision(poses,source,support,patch):
    grade=json.loads((SOURCE/"grade.json").read_text())
    before=source["Collision-"+HOST].copy().apply_transform(poses)
    s0,s1=grade["span_m"]
    y=grade["floor_height_m"]
    beam=grade["beam_heights_m"][1]
    outline_low=np.array([s0,y-.14,-2.30])
    outline_high=np.array([s1,beam+.005,1.1])
    host=slot_parts(before,outline_low,outline_high)
    removed=before.volume-sum(m.volume for m in host)
    edited=[]
    for key,mesh in support.items():
        solid=mesh.copy()
        solid.merge_vertices(digits_vertex=4)
        solid.update_faces(solid.nondegenerate_faces())
        solid.apply_transform(poses)
        if not solid.is_volume:
            raise ValueError(f"Open baseline at {key}")
        low=np.array([s0+.01,y-.14,-2.216])
        high=np.array([s1-.01,y+.62,.84])
        parts=slot_parts(solid,low,high)
        edited.extend(parts)
    return host,edited,removed


def main():
    origin,poses,bodies,placements,walk,support,unchanged=fixture()
    patch=patch_for(poses)
    host,edited,removed=fit_collision(poses,bodies,support,patch)
    grade=json.loads((SOURCE/"grade.json").read_text())
    y=grade["floor_height_m"]
    s0,s1=grade["span_m"]
    piers=np.array(grade["pier_centers_m"])
    structural={name:m for name,m in patch.items() if name.startswith("pier_") or name in
                {"gallery_floor","beam","west_return","east_return","recess_backing"}}
    used=trimesh.util.concatenate([*host,*structural.values()])
    hulls=trimesh.util.concatenate([body.convex_hull for body in host]+[body.convex_hull for name,body in structural.items()])
    bay_mids=(piers[1:]+piers[:-1])*.5
    stations=np.array([[a,y+h] for a in bay_mids for h in (.25,.64,1.15,1.65,2.05,2.45,3.15)])
    result={"host_parts":len(host),"ground_and_paving_parts":len(edited),
            "removed_stock_collision_cubic_m":float(removed),
            "paired_opening_rays":len(stations),
            "new_host_or_fixture_nearest_depth_m":front(used,stations).tolist(),
            "worst_convex_host_or_fixture_depth_m":float(front(hulls,stations).max())}
    s=np.arange(s0+.012,s1,.07)
    dd=np.arange(-2.12,.832,.027)
    interior=np.array([[a,d] for a in s for d in dd if min(abs(a-piers)) > .64])
    physical=trimesh.util.concatenate([*edited,patch["gallery_floor"],unchanged])
    visible=mesh_heights(physical,interior)
    result["interior_support_probes"]=len(interior)
    result["interior_surfaces_low_high_error_m"]=[float(np.nanmin(visible-y)),float(np.nanmax(visible-y))]
    result["interior_missing"]=int((~np.isfinite(visible)).sum())
    result["interior_buried_over_2cm"]=int((visible>y+.020).sum())
    # Follow six bays and surveyed porch, then a path lane 35 cm toward the plaza.
    join_locations=np.array([[s,d] for s in bay_mids for d in np.linspace(.80,1.75,23)])
    heights=mesh_heights(physical,join_locations).reshape(6,-1)
    result["six_shallow_approach_join_max_m"]=float(np.nanmax(abs(np.diff(heights,axis=1))))
    result["six_shallow_approaches_missing"]=int((~np.isfinite(heights)).sum())
    entry=np.array([[18.07,d] for d in np.linspace(-.25,2.70,59)])
    entry_y=mesh_heights(physical,entry)
    result["entry_from_map_missing"]=int((~np.isfinite(entry_y)).sum())
    result["entry_from_map_max_height_change_m"]=float(np.nanmax(abs(np.diff(entry_y))))
    exterior=np.array([[s,1.55] for s in np.linspace(s0-.35,s1+.35,290)])
    before=mesh_heights(walk,exterior)
    after=mesh_heights(physical,exterior)
    paired=np.isfinite(before)&np.isfinite(after)
    result["exterior_unchanged_profile_probes"]=int(paired.sum())
    result["exterior_profile_max_error_m"]=float(np.nanmax(abs(before[paired]-after[paired])))
    result["exterior_visible_support_regressions"]=int((np.isfinite(before)&~np.isfinite(after)).sum())
    result["exterior_base_missing"]=int((~np.isfinite(before)).sum())
    result["min_open_bay_width_m"]=float(np.diff(piers).min()-grade["pier_width_m"])
    assert result["exterior_visible_support_regressions"]==0 and result["exterior_profile_max_error_m"]<.002
    assert result["interior_missing"]==0 and result["interior_buried_over_2cm"]==0
    assert result["six_shallow_approach_join_max_m"]<.075 and result["entry_from_map_max_height_change_m"]<.055
    (HERE/"trial-collision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
