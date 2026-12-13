"""Offline native candidate for the measured McCone south canopy/guardrail."""
from hashlib import file_digest

import json

import numpy as np
import trimesh

from measure import BUILD, FEATURE, FLIGHTS, HERE, axis, local, once, origin, out, start
from audit_native_walls import streamed_values
from probe import payload_geometry
from worldblox import studio_preview

HOST = f"r00_c04_{FEATURE}_0_0_0_building"
SLAB = f"r00_c04_{FEATURE}_south_canopy_slab"
RAIL = f"r00_c04_{FEATURE}_south_canopy_guardrail"
SCALE = .28
BACK = -.12
THICKNESS = .23


def assembly(rows):
    s, d, z = np.asarray(rows).T
    pos = start + s[:, None] * axis + d[:, None] * out
    return np.column_stack((pos[:, 0], z, pos[:, 1])) - origin


def box(bounds, rgb):
    lo, hi = np.asarray(bounds).reshape(2, 3)
    mesh = trimesh.creation.box(extents=hi-lo)
    mesh.vertices = assembly(mesh.vertices+(lo+hi)/2)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = [*rgb,255]
    return mesh


def load_points(flight):
    return np.load(HERE / f"{flight}.npz")["points"]


def slab_mask(p):
    s,d,z = p[:,:3].T
    return (s>8.35)&(s<22.2)&(d>.10)&(d<1.40)&(z>97.40)&(z<98.06)


def fit(p):
    deck = p[slab_mask(p)]
    first, last = np.quantile(deck[:, 0],[.002,.998])
    # A finite laser footprint can straddle the front edge. Use the 99th percentile.
    front = float(np.quantile(deck[:,1],.99))
    top = float(np.median(deck[:,2]))
    s,d,z = p[:,:3].T
    cap = p[(s>first)&(s<last)&(d>.40)&(d<front)&(z>98.56)&(z<98.90)]
    assert len(cap)>20 and len(deck)>500
    rail_d, rail_top = np.median(cap[:,1:3],axis=0)
    return first,last,front,top,rail_d,rail_top,len(deck),len(cap)


def make_meshes(first,last,front,top,rail_d,rail_top):
    slab = box((first,BACK,top-THICKNESS,last,front,top),(185,175,151))
    rgb = (114,111,96)
    a,b = first+.055,last-.055
    pieces = []
    for z,w in ((rail_top-.025,.050),(top+.105,.034)):
        pieces.append(box((a-.024,rail_d-w/2,z-w/2,b+.024,rail_d+w/2,z+w/2),rgb))
        for s in (a,b):
            pieces.append(box((s-w/2,BACK,z-w/2,s+w/2,rail_d-w/2,z+w/2),rgb))
    for s in np.linspace(a,b,49):
        w=.025 if abs(s-a)>.01 and abs(s-b)>.01 else .044
        pieces.append(box((s-w/2,rail_d-w/2,top-.018,s+w/2,rail_d+w/2,rail_top-.047),rgb))
    for s in (a,b):
        for d in np.linspace(.09,rail_d,5)[:-1]:
            pieces.append(box((s-.014,d-.014,top-.018,s+.014,d+.014,rail_top-.047),rgb))
    return {SLAB:slab,RAIL:trimesh.util.concatenate(pieces)}


def placements(path):
    selected={}
    for (kind,*_), raw in streamed_values(path,{"FacadeBatches","LocalFacadePlacements"}):
        packet=json.loads(raw)
        for item in packet["modules"] if kind=="LocalFacadePlacements" else packet:
            if item["feature"] == FEATURE:
                selected[item["id"]]=item
    return selected


def positioned(mesh,item):
    xyz=mesh.vertices.copy()
    x,y,z = (xyz*np.array([item.get(f"{dim}Scale",1) for dim in ("width","height","depth")])).T
    dx,dz=item["along"]
    return np.column_stack((dx*x-dz*z,y,dz*x+dx*z))+item["xyz"]


def as_local(xyz):
    return local((xyz+origin)[:,[0,2,1]])


def intersects_bounds(triangles,bounds):
    lo,hi=bounds
    return np.any(np.all(triangles.min(axis=1)<hi,axis=1)&np.all(triangles.max(axis=1)>lo,axis=1))


def rays(mesh, positions, vector):
    if not len(positions):
        return np.empty(0)
    hits, indices, _ = mesh.ray.intersects_location(positions,np.tile(vector,(len(positions),1)),multiple_hits=False)
    z = np.full(len(positions),np.nan)
    z[indices] = hits[:,1]+origin[1]
    return z


def grade_slabs(baseline,after):
    p=load_points(FLIGHTS[1])
    holdout=p[slab_mask(p),:3].copy()
    eye=holdout.copy()
    eye[:,2]+=0.9
    result={}
    for name,mesh in (("host",baseline),("host_plus_candidate",after)):
        error=abs(rays(mesh,assembly(eye),[0,-1,0])-holdout[:,2])
        result[name]=dict(returns=len(holdout),hits=int(np.isfinite(error).sum()),
                          within_0_25m=int((error<.25).sum()),
                          mae_on_hits_m=float(np.nanmean(error)) if np.isfinite(error).any() else None,
                          p90_on_hits_m=float(np.nanquantile(error,.9)) if np.isfinite(error).any() else None,
                          rows=np.c_[holdout,np.nan_to_num(error,nan=-1)].tolist())
    good=np.array(result["host_plus_candidate"]["rows"])[:,3]
    result["host_plus_candidate"]["median_inlier_error_m"]=float(np.median(good[good<.25]))
    return result


def main():
    host_path = once(BUILD)
    primary=load_points(FLIGHTS[0])
    first,last,front,top,rail_d,rail_top,fit_n,rail_n = fit(primary)
    meshes=make_meshes(first,last,front,top,rail_d,rail_top)
    source_placements=placements(host_path)
    south=[item for item in source_placements.values() if item["wall"]==FEATURE+"-0-3"]
    kits={"Kit-"+item["kit"] for item in south}
    context=payload_geometry(host_path,lambda node: node in kits or node in {
        HOST+"-wall-finish","Collision-"+HOST,"r00_c04_ground","r01_c04_ground"
    })
    shell=context["Collision-"+HOST]
    slab_box=np.array([[first+.025,BACK,top-THICKNESS],[last-.025,front,top]])
    rail_box=np.array([[first+.12,rail_d-.03,top],[last-.12,rail_d+.03,rail_top]])
    # Only placements that actually overlap the new geometry are eligible for removal.
    suppress=[]
    for item in south:
        kit=context["Kit-"+item["kit"]]
        tri=as_local(positioned(kit,item))[kit.faces]
        if intersects_bounds(tri,slab_box) or intersects_bounds(tri,rail_box):
            suppress.append(item["id"])
    assert not suppress, f"Review newly conflicting modules: {suppress}"

    with host_path.open("rb") as handle:
        digest=file_digest(handle,"sha256").hexdigest()
    destination=HERE/"McCone south canopy.rbxlx"
    root,payload,arrays,images,meta=studio_preview.preview_document(destination.stem,SCALE)
    meta["sources"]=[dict(file=str(host_path),sha256=digest)]
    packed_bounds=[]
    for node,mesh in meshes.items():
        packed_bounds.extend(studio_preview.pack_node(np.eye(4),mesh,{"vertex_colors":mesh.visual.vertex_colors},
                             np.zeros(3),SCALE,arrays,images,meta,node,"r00_c04"))
        meta["meshes"][-1]["walkable"]=False
    studio_preview.write_preview(root,payload,meta,packed_bounds,destination)
    native=payload_geometry(destination,lambda node: node in meshes)
    topology={}
    for node,mesh in native.items():
        mesh.merge_vertices(digits_vertex=6)
        parts=mesh.split(only_watertight=False)
        drift=np.max(abs(mesh.triangles-meshes[node].triangles))
        assert drift<.00002 and all(part.is_volume for part in parts) and mesh.area_faces.min()>1e-6
        topology[node]=dict(faces=len(mesh.faces),closed_positive_components=len(parts),
                            max_native_coordinate_drift_m=float(drift),min_face_area_m2=float(mesh.area_faces.min()))
    seam_s=np.linspace(first+.10,last-.10,101)
    seam_eyes=assembly(np.column_stack((seam_s,np.full_like(seam_s,.5),np.full_like(seam_s,top-.10))))
    seam_hits,_,_=shell.ray.intersects_location(seam_eyes,np.tile([-out[0],0,-out[1]],(len(seam_s),1)),multiple_hits=False)
    finish_hits,_,_=context[HOST+"-wall-finish"].ray.intersects_location(
        seam_eyes,np.tile([-out[0],0,-out[1]],(len(seam_s),1)),multiple_hits=False)
    wall_depth=as_local(seam_hits)[:,1]
    visual_depth=as_local(finish_hits)[:,1]
    assert len(visual_depth)==len(seam_s) and visual_depth.min()>BACK and visual_depth.max()<front
    assert len(wall_depth)==len(seam_s) and wall_depth.min()>BACK and wall_depth.max()<front
    baseline=trimesh.util.concatenate([value for key,value in context.items() if key.endswith("_ground")]+[shell])
    after=trimesh.util.concatenate([baseline,native[SLAB]])
    holdout=grade_slabs(baseline,after)
    assert holdout["host_plus_candidate"]["within_0_25m"]>holdout["host"]["within_0_25m"]
    scene=trimesh.Scene()
    for node,mesh in meshes.items():
        scene.add_geometry(mesh,node_name=node,geom_name=node)
    scene.export(HERE/"mccone-south-canopy.glb")
    clay=trimesh.Scene()
    wall=context[HOST+"-wall-finish"]
    wall.visual.vertex_colors=[180,171,151,255]
    clay.add_geometry(wall,node_name="host wall")
    for key,mesh in context.items():
        if key.endswith("_ground"):
            mesh.visual.vertex_colors=[142,143,130,255]
            clay.add_geometry(mesh,node_name=key)
    for item in south:
        kit=context["Kit-"+item["kit"]].copy()
        kit.vertices=positioned(kit,item)
        kit.visual.vertex_colors=[80,83,83,255]
        clay.add_geometry(kit,node_name=item["id"])
    clay.export(HERE/"mccone-context.glb")
    review=dict(status="verified local candidate; merge decision pending", feature=FEATURE, tile="r00_c04",
        native_host=str(host_path), host_sha256=digest, meters_per_stud=SCALE,
        assembly_origin_east_up_south_m=origin.tolist(), frame=dict(station_zero_east_south_m=start.tolist(),
        axis_east_south=axis.tolist(), outward_east_south=out.tolist()),
        observed=dict(south_photo="Thin full-width concrete slab serving as the entrance cover. Rail across front and sides.",
          primary_fit=dict(slab_start_m=first,slab_end_m=last,slab_width_m=last-first,
                           slab_front_depth_from_mapped_wall_m=front,slab_top_elevation_m=top,
                           slab_returns=fit_n,rail_front_depth_m=rail_d,rail_top_elevation_m=rail_top,
                           rail_candidate_returns=rail_n),
          facade_setback_hint_m="2021 wall-adjacent returns outside balcony span concentrate near -1.275 m in the mapped wall frame."),
        assumed=dict(slab_thickness_m=THICKNESS,hidden_back_m=BACK,rail_spacing_and_profile="Approximate bars and side returns from ground-photo silhouette.",
                     finish="Approximate painted neutral metal and warm concrete, without photo pixels."),
        scope_limitations=["The packed wall is forward of the observed back wall. This backed fragment hides part of the surveyed balcony plan depth.",
          "No facade apertures, stairs, ramp, underside services, west balcony, roof or other building sides reconstructed.",
          "The legacy doorway and window grid remain visibly unlike the official photo in the contextual clay comparison.",
          "Four of 12 2018 slab returns lie 0.009–0.175 m beyond the fitted front edge. The raw model retains the 2021 fit.",

          "No collision or walking-route change. Studio runtime was outside scope.",
          "The official plan packet is an undimensioned evacuation diagram. Metric scale comes from the projected footprint and airborne returns, with no CAD slab dimension verified.",
          "Earlier plan excerpt and 2018 LiDAR do not resolve railing cross sections or hidden structure."],
        provenance=[
          dict(url="https://odac.berkeley.edu/wayfinding/campus-buildings/mccone-hall",date=None,
               files=["d1bd91722ef871197e.jpg","1e601f282d9082cc74.jpg"],use="South frontage, fascia and soffit. Official photos are undated reference only."),
          dict(url="https://geography.berkeley.edu/sites/default/files/mccone_bep_2023.pdf", date="2023-04-27 PDF metadata",
               use="Ground-floor exit context, not dimensional",page=18),
          dict(url="https://www.openstreetmap.org/way/24025437",use="Georeferenced south-wall datum for host placement"),
          dict(url=f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{FLIGHTS[0]}/ept.json",date="2021",use="Slab and probable rail top return fit"),
          dict(url=f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{FLIGHTS[1]}/ept.json",date="2018",use="Raw independent holdout, no datum adjustment")],
        legacy=dict(matching_feature_placements=len(source_placements),south_placements_checked=len(south),
                    suppress_placement_ids=suppress, replace_nodes=[], add_nodes=[SLAB,RAIL]),
        backing=dict(stations=len(wall_depth),min_overlap_m=float(wall_depth.min()-BACK),max_overlap_m=float(wall_depth.max()-BACK)),
        native_topology=topology,independent_2018=holdout,
        visual_wall_backing=dict(stations=len(visual_depth),min_overlap_m=float(visual_depth.min()-BACK),
                                 max_overlap_m=float(visual_depth.max()-BACK)))
    (HERE/"review.json").write_text(json.dumps(review,indent=2)+"\n")
    print(json.dumps({k:review[k] for k in ("observed","legacy","backing","native_topology")},indent=2))
    print({key:{k:v for k,v in val.items() if k!="rows"} for key,val in holdout.items()})


if __name__=="__main__":
    main()
