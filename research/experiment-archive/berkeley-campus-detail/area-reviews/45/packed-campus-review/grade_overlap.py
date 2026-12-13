"""Compare accepted Valley portal relief against the latest full native campus."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import shapely
import trimesh

import inspect_archive as src
from inspect_archive import depths, world_to_wall
from replay import footprint, TARGET

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
NATIVE = Path("build/berkeley-campus-detail/ground-photo-campus")


def local_patch(origin):
    scene = trimesh.load_scene(BASE/"valley-north-portals-assembled.glb",process=False)
    out={}
    for node in scene.graph.nodes_geometry:
        tf,key=scene.graph[node]
        out[node]=scene.geometry[key].copy().apply_transform(tf).apply_translation(origin).apply_transform(world_to_wall())
    return out


def raster(geometry, area_step=.023):
    a,b,c,d=geometry.bounds
    s,z=np.meshgrid(np.arange(a+area_step/2,c,area_step),np.arange(b+area_step/2,d,area_step))
    selected=shapely.contains_xy(geometry,s,z)
    return np.c_[s[selected],z[selected]]


def transformed_kit(placement, local, origin):
    dx,dz=placement["along"]
    pose=np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
    scale=np.array([placement.get(k,1) for k in ("widthScale","heightScale","depthScale")])
    points=(local*scale)@pose.T+placement["xyz"]+origin
    mesh=trimesh.Trimesh(points.reshape(-1,3),np.arange(points.size//3).reshape(-1,3),process=False)
    return mesh.apply_transform(world_to_wall())


def draw(outlines,proposals,cal):
    raw=Image.open("build/valley-photo/exterior.jpg").resize(tuple(cal["pixel_size"])).convert("RGB")
    canvas=ImageDraw.Draw(raw)
    def pixel(point):
        s,z=point
        return 430+(s-cal["canopy_center_station_m"])/cal["x_m_per_pixel"],551-(z-cal["threshold_primary_m"])/cal["y_m_per_pixel"]
    def rings(geometry):
        return [g.exterior.coords for g in shapely.get_parts(geometry) if g.geom_type=="Polygon"]
    for shape in outlines:
        for ring in rings(shape):
            canvas.line([pixel(xy) for xy in ring],fill="#00f28d",width=2)
    for data,shape in proposals:
        rgb="#ffee67" if data["portal_overlap_fraction"]<.25 else "#fa4770"
        for ring in rings(shape):
            canvas.line([pixel(xy) for xy in ring],fill=rgb,width=2)
        a,b,c,d=shape.bounds
        canvas.text(pixel((c,d)),data["id"].rsplit("-",2)[-2]+"-"+data["id"].split("-")[-1],fill=rgb)
    raw.crop((265,276,602,573)).resize((1011,891)).save(HERE/"photo-window-conflicts.png")


def main():
    src.NATIVE=NATIVE
    origin,scale,meshes,placements,kits=src.native()
    patch=local_patch(origin)
    release=json.loads((BASE/"review.json").read_bytes())
    bounds=[tuple(m["stations_m"]) for m in release["measurements"]]
    faces=np.concatenate([m.triangles for m in patch.values()])
    relief=patch["Valley-North-Portal-Relief"]
    all_faces=trimesh.util.concatenate(list(patch.values()))
    parts=relief.split(only_watertight=False)
    outlines=[footprint(np.concatenate([p.triangles for p in parts if s0-.10<=p.centroid[0]<=s1+.10]))
              for s0,s1 in bounds]
    candidates=[]
    proposed=[]
    for placement in placements:
        body=transformed_kit(placement,np.concatenate(kits[placement["kit"]]),origin)
        if body.bounds[1,1]<2.7 or body.bounds[1,0]<47.6 or body.bounds[0,0]>59.2:
            continue
        shape=footprint(body.triangles)
        overlap=[shape.intersection(h) for h in outlines]
        hits=[float(value.area) for value in overlap]
        if max(hits)<1e-5:
            continue
        sample=raster(shapely.union_all(overlap))
        old=depths(body,sample)
        new=depths(all_faces,sample)
        valid=np.isfinite(old)&np.isfinite(new)
        diff=old[valid]-new[valid]
        mx=max(hits)
        report={"id":placement["id"],"kit":placement["kit"],"silhouette_m2":float(shape.area),
                "overlap_m2":mx,"portal_overlap_fraction":mx/shape.area,"projected_bounds":shape.bounds,
                "comparisons":len(diff),"old_in_front_gt_2mm":int((diff>.002).sum()),
                "old_behind_gt_2mm":int((diff<-.002).sum()),
                "old_minus_new_m":[float(v) for v in (min(diff),max(diff))] if len(diff) else []}
        candidates.append(report)
        proposed.append((report,shape))
    baked={}
    for name,body in meshes.items():
        if not name.endswith(("_mapped_doors","_surveyed_wall_bands")):
            continue
        nearby=body.triangles[body.triangles[:,:,1].min(axis=1)>2.7]
        shape=footprint(nearby)
        entries=[]
        for i,p in enumerate(outlines):
            overlap=shape.intersection(p)
            if overlap.area<1e-8:
                continue
            coords=raster(overlap,.005)
            old=depths(body,coords)
            new=depths(all_faces,coords)
            valid=np.isfinite(old)&np.isfinite(new)
            diff=old[valid]-new[valid]
            entries.append({"portal":i+1,"overlap_m2":float(overlap.area),"depth_checks":len(diff),
                            "old_forward_m":[float(diff.min()),float(diff.max())],
                            "overlap_bounds_wall_frame_m":list(overlap.bounds)})
        baked[name]=entries
    proxy=meshes["Collision-"+TARGET]
    wall=meshes[TARGET+"-wall-finish"]
    centers=np.array([b.bounds.mean(axis=0)[[0,2]] for m in patch.values()
                      for b in m.split(only_watertight=False)])
    host=depths(proxy,centers)
    face=depths(all_faces,centers)
    visibility=depths(wall,centers)
    result={"target":str(NATIVE),"scale":scale,"origin_m":origin.tolist(),
            "asset_sha256":sha256((BASE/"valley-north-portals-assembled.glb").read_bytes()).hexdigest(),
            "old_and_new_suppression_ids_match":sorted(p["id"] for p in candidates)==sorted(
                p["id"] for p in release["candidate_suppressions"]),
            "proposed_suppressions":candidates,"older_baked_detail":baked,
            "proxy_checks":len(host),"visual_backing_checks":int(np.isfinite(visibility).sum()),
            "minimum_portal_front_clearance_m":float((face-host).min())}
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    draw(outlines,proposed,json.loads(Path("research/transfer/front-photo/valley.json").read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
