"""Local Evans photograph replay preserving the native roof, foundation and collision proxy."""

from pathlib import Path
import json
import numpy as np
import trimesh

from inspect_evans import ARCHIVE, NATIVE, TARGET, HERE, data_for_views, packed_native, old_archive, as_triangles
from trial import frame
from worldblox.experiment import mesh_heights
from worldblox.architectural_materials import metric_uv
from worldblox.export import linear_colors
from build_pilot import package
from benchmark_native import geometry_columns, load_place, once


def chop(points,axis,boundary):
    outer = points[:,axis]>boundary
    if outer.all():
        return points,np.empty((0,3))
    if not outer.any():
        return np.empty((0,3)),points
    above,below=[],[]
    for i in range(len(points)):
        prior=i-1
        a,b=points[prior],points[i]
        if outer[i]!=outer[prior]:
            edge=a+(b-a)*((boundary-a[axis])/(b[axis]-a[axis]))
            above.append(edge)
            below.append(edge)
        (above if outer[i] else below).append(b)
    return np.array(above),np.array(below)


def fan(points):
    return [[points[0],points[i],points[i+1]] for i in range(1,len(points)-1)]


def clip_box(triangles, low, high, inside):
    close=((triangles.max(axis=1)>=low)&(triangles.min(axis=1)<=high)).all(axis=1)
    chosen=[] if inside else list(triangles[~close])
    for triangle in triangles[close]:
        candidate=triangle
        for axis,bounds in enumerate(zip(low,high)):
            outside,candidate=chop(candidate,axis,bounds[0])
            if not inside:
                chosen.extend(fan(candidate))
            candidate=outside
            if len(candidate)<3:
                break
            outside,candidate=chop(candidate,axis,bounds[1])
            if not inside:
                chosen.extend(fan(outside))
            if len(candidate)<3:
                break
        if inside:
            chosen.extend(fan(candidate))
    return np.asarray(chosen).reshape(-1,3,3)


def clips_for(view):
    for row in range(len(view["bays"])):
        local=[window for window in view["windows"] if window["bay"]==row]
        if not local:
            continue
        s0=min(t["left"] for t in local)-.082
        s1=max(t["right"] for t in local)+.082
        z0=min(t["low"] for t in local)-.105
        z1=max(t["high"] for t in local)+.105
        yield np.array([s0,.48,z0]), np.array([s1,5.9,z1])


def upper_band_seam(native, archived, low, high):
    """Return the portions of the inset side/reveal visible at the trim edge."""
    s0,_,z0=low
    s1,_,z1=high
    boundary=np.array([[s0,z0],[s1,z0],[s1,z1],[s0,z1]])
    strips=[]
    for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
        n=int(np.ceil(np.linalg.norm(b-a)/.135))
        footprint=a+np.linspace(0,1,n+1)[:,None]*(b-a)
        na=mesh_heights(native,footprint)
        ar=mesh_heights(archived,footprint)
        valid=np.isfinite(na)&np.isfinite(ar)&(na>.48)&(ar>.48)
        if not valid.all():
            raise ValueError(f"Native and archived facade polygons do not support the bay seam {a}, {b}")
        p=np.c_[footprint[:,0],na,footprint[:,1]]
        q=np.c_[footprint[:,0],ar,footprint[:,1]]
        for i in range(n):
            strips.extend([[p[i],q[i],q[i+1]],[p[i],q[i+1],p[i+1]]])
    return np.asarray(strips)


def colored(triangles, color):
    result=as_triangles(triangles)
    result.visual.vertex_colors=linear_colors(np.tile([*color,255],(len(result.vertices),1)))
    return result


def area_check(cutwall, boxes, xyz):
    copies=[trimesh.Trimesh(ti.reshape(-1,3),np.arange(ti.size//3).reshape(-1,3),process=False)
            for ti in (cutwall,*boxes.values()) if ti.size]
    return np.fmax.reduce([mesh_heights(body,xyz) for body in copies])


def analyze(native, archived):
    visual=native[TARGET+"-wall-finish"].copy()
    fitted={}
    for name,num,data,raw,_,_,node in data_for_views():
        to_wall=frame(raw[0])
        to_world=np.linalg.inv(to_wall)
        host=archived[TARGET].copy().apply_transform(to_wall)
        proxy=native["Collision-"+TARGET].copy().apply_transform(to_wall)
        cut=visual.copy().apply_transform(to_wall).triangles
        archived_triangles=host.triangles
        bands,shows=[],[]
        accepted=[]
        for lo,hi in clips_for(data):
            removed=clip_box(cut,lo,hi,inside=True)
            replacement=clip_box(archived_triangles,lo,hi,inside=True)
            seam=upper_band_seam(proxy,host,lo,hi)
            if not len(removed) or not len(replacement):
                raise ValueError("Expected one native and one archived wall slab per bay")
            cut=clip_box(cut,lo,hi,inside=False)
            bands.extend(replacement)
            shows.extend(seam)
            accepted.append((lo,hi))
        inserts=archived[node].copy().apply_transform(to_wall).triangles
        names={"panes":inserts,"archived_band":np.asarray(bands),"seam":np.asarray(shows)}
        windows=data["windows"]
        xy=[]; expected=[]
        for w in windows:
            mid=(w["high"]+w["low"])/2
            xy.extend([[w["left"]+(w["right"]-w["left"])*.24,mid],[w["left"]+.02,mid]])
            expected.extend([w["depth"]-.145,w["depth"]-.065])
        actual=area_check(cut,names,np.asarray(xy))
        precision=abs(actual-expected)
        if not np.isfinite(actual).all() or precision.max()>.002:
            raise ValueError(f"{name} window occlusion: passed {int((precision<.002).sum())}/{len(actual)}; max {np.nanmax(precision)}")
        visual=as_triangles(cut).apply_transform(to_world)
        replacement=colored(np.concatenate([names["archived_band"],names["seam"]]),(158,148,130))
        fitted[name]={"poses":to_wall,"panes":archived[node],"bands":replacement.apply_transform(to_world),
            "windows":len(windows),"registered_paneframe_probes":len(actual),"max_error_m":float(precision.max()),
            "limits":accepted}
    return visual,fitted


def placement_ids(placements, fitted, origin):
    removed=set()
    for row in fitted.values():
        for p in placements:
            if p.get("feature")!="r6411209":
                continue
            sample=trimesh.transform_points([np.asarray(p["xyz"])+origin],row["poses"])[0]
            if any(np.all((sample>=lo-[.8,.3,.8])&(sample<=hi+[.8,.3,.8])) for lo,hi in row["limits"]):
                removed.add(p["id"])
    return removed


def apply_to_scene(surface, placed, origin, proxies, finishes):
    """Apply in the native compiler after tint_shell, using the local frozen fit files."""
    world = np.asarray(origin)
    wall = TARGET+"-wall-finish"
    matrix,key = surface.graph[wall]
    proxy_tf,proxy = proxies[TARGET]
    source = {
        wall:surface.geometry[key].copy().apply_transform(matrix).apply_translation(world),
        "Collision-"+TARGET:proxy.copy().apply_transform(proxy_tf).apply_translation(world),
    }
    visual,fitted = analyze(source,old_archive(ARCHIVE))
    finish = finishes[TARGET]
    updated = surface.copy()
    updated.delete_geometry(key)
    local = visual.apply_translation(-world).apply_transform(np.linalg.inv(matrix))
    weathering = finish in {"stone","granite","brick","russet_brick","sand_brick"}
    updated.add_geometry(metric_uv(local,finish,facade_detail=weathering),
                         node_name=wall,geom_name=wall,transform=matrix)
    for view,row in fitted.items():
        for kind in ("panes","bands"):
            body=row[kind].copy().apply_translation(-world)
            node=f"r01_c05_evans_photo_{view}_{kind}"
            if kind=="bands":
                body=metric_uv(body,finish,facade_detail=weathering)
            updated.add_geometry(body,node_name=node,geom_name=node)
    removed=placement_ids(placed,fitted,world)
    evidence = {
        "feature":"r6411209",
        "window_counts":{name:row["windows"] for name,row in fitted.items()},
        "window_depth_probes":{name:row["registered_paneframe_probes"] for name,row in fitted.items()},
        "generic_modules_suppressed":len(removed),
        "calibration":"P204–214 archived registered photographs",
        "collision_proxy":"retained",
        "roof":"retained",
    }
    return updated,[entry for entry in placed if entry["id"] not in removed],evidence


def main():
    native,placements=packed_native(NATIVE)
    archive=old_archive(ARCHIVE)
    final,fitted=analyze(native,archive)
    origin=np.array(json.loads((NATIVE/"Rebuilt/geometry/manifest.json").read_text())["assembled_origin_east_up_south_m"])
    scene=trimesh.Scene()
    original_wall=native[TARGET+"-wall-finish"]
    native[TARGET+"-wall-finish"]=final
    proxies={TARGET:(np.eye(4),native.pop("Collision-"+TARGET).apply_translation(-origin))}
    for name,body in native.items():
        if body.visual.kind is None:
            body.visual.vertex_colors=linear_colors(np.tile([158,148,130,255],(len(body.vertices),1)))
        scene.add_geometry(body.copy().apply_translation(-origin),node_name=name,geom_name=name)
    for name,row in fitted.items():
        for kind in ("panes","bands"):
            body=row[kind].copy().apply_translation(-origin)
            key=f"r01_c05_evans_photo_{name}_{kind}"
            scene.add_geometry(body,node_name=key,geom_name=key)
    removed=placement_ids(placements,fitted,origin)
    out=HERE/"native-probe"/"Roblox Studio"
    out.mkdir(exist_ok=True,parents=True)
    place=package(scene,"Evans Photo Bay Survey Probe",out,{},[],[dict(eye=[0,10,0],target=[0,0,0])],
                  "two calibrated research photos",collision_proxies=proxies,overview_only=True)
    metadata,_,blobs,_,_=load_place(place)
    native_probe={}
    for part in metadata["meshes"]:
        xyz=geometry_columns(part,blobs[part["key"]])[0]
        tris=(xyz+part["center"])*metadata["metersPerStud"]+origin
        native_probe.setdefault(part["node"],[]).append(tris)
    # Validate the same pane/frame depths after separate native chunks are reassembled.
    all_visible=as_triangles(np.concatenate([tr for node,parts in native_probe.items() if not node.startswith("Collision-") for tr in parts]))
    output={}
    for name,num,view,raw,*_ in data_for_views():
        scene_view=all_visible.copy().apply_transform(frame(raw[0]))
        probes=[]; expected=[]
        for w in view["windows"]:
            mid=(w["high"]+w["low"])/2
            probes.extend([[w["left"]+(w["right"]-w["left"])*.24,mid],[w["left"]+.02,mid]])
            expected.extend([w["depth"]-.145,w["depth"]-.065])
        error=abs(mesh_heights(scene_view,np.array(probes))-expected)
        assert np.isfinite(error).all() and error.max()<.2e-2
        old=raw[1]
        eligible=(old["z"]>=110)&(old["z"]<=144)
        samples=np.c_[old["st"][eligible],old["z"][eligible]]
        truth=old["side"][eligible]
        before=original_wall.copy().apply_transform(frame(raw[0]))
        original=mesh_heights(before,samples)
        rebuilt=mesh_heights(scene_view,samples)
        valid=np.isfinite(original)&np.isfinite(rebuilt)
        residual0=abs(original[valid]-truth[valid])
        residual1=abs(rebuilt[valid]-truth[valid])
        output[name]={"accepted_windows":fitted[name]["windows"],"serialized_depth_checks":len(error),
                      "max_opening_depth_error_m":float(error.max()),
                      "older_pairs":int(valid.sum()),"before_older_mae_m":float(residual0.mean()),
                      "after_older_mae_m":float(residual1.mean())}
    report={"views":output,"suppressed_stock_ids":sorted(removed),"roof_mesh_retained":TARGET+"-roof-finish",
            "collision_mesh_retained":"Collision-"+TARGET}
    (HERE/"replay-validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
