"""Run from the Worldblox root. Produce a visual-only native fragment and exact-host patch."""
from native import *
from calibrate import control, crown, curve, ground_support, holdout, mapped_span, q18, span, threshold, width
from shapely import Polygon, box, orient_polygons, union_all
from worldblox import studio_preview
from worldblox.architectural_facade import WallFrame, panel, returns

DEPTH = 3.30
CENTER = .32
SPRING = 2.20
RISE = 1.60
WALL = HOST + "-wall-finish"
WALL_FRAME = WallFrame(MOUTH - ORIGIN[[0,2]], AXIS, -IN, 5.08)
SUPPRESS = {"facade-w24025424-0-5-0-2", "facade-w24025424-0-5-0-3"}
APPEARANCE = {
    "wall": (210, 197, 172, 255),
    "molding": (224, 209, 182, 255),
    "soffit": (164, 151, 129, 255),
    "backing": (79, 74, 64, 255),
    "brick_floor": (116, 69, 57, 255),
}

def colored(mesh, color):
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.tile(color, (len(mesh.vertices), 1)))
    return mesh

def first(mesh, starts, heading):
    starts = np.asarray(starts)
    hits, ids, _ = mesh.ray.intersects_location(starts, np.tile(heading,(len(starts),1)),
                                                multiple_hits=False)
    result = np.full(starts.shape, np.nan)
    result[ids] = hits.reshape(-1,3)
    return result

def partition(polygon, normal, offset):
    """Split a convex 3D polygon at an oriented plane, retaining source winding."""
    inside, outside = [], []
    distances = polygon @ normal - offset
    for q, r, a, b in zip(polygon, np.roll(polygon,-1,axis=0), distances, np.roll(distances,-1)):
        (inside if a<=0 else outside).append(q)
        if (a<0<b) or (b<0<a):
            point=q+(r-q)*(a/(a-b))
            inside.append(point)
            outside.append(point)
        elif a==0 and b>0:
            outside.append(q)
        elif a>0 and b==0:
            outside.append(r)
    return np.asarray(inside), np.asarray(outside)

def subtract_aperture(triangles, profile):
    polygon=np.asarray(orient_polygons(profile).exterior.coords) + [0,ORIGIN[1]]
    edges=np.diff(polygon,axis=0)
    normals=np.c_[edges[:,1],-edges[:,0],np.zeros(len(edges))]
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    limits=np.einsum("ij,ij->i",normals[:,:2],polygon[:-1])
    planes=list(zip(normals,limits)) + [(np.array([0,0,-1]),.12),(np.array([0,0,1]),DEPTH)]
    coords=local(triangles)
    limits_xyz=np.r_[polygon.min(axis=0),-.12],np.r_[polygon.max(axis=0),DEPTH]
    in_crop=np.all((coords.max(axis=1)>=limits_xyz[0])&(coords.min(axis=1)<=limits_xyz[1]),axis=1)
    removed, fragments, parents, area=[],[],[],0.
    for i in np.flatnonzero(in_crop):
        remaining=coords[i]
        outside=[]
        for normal,offset in planes:
            remaining,part=partition(remaining,normal,offset)
            if len(part)>=3:
                outside.extend([part[[0,j,j+1]] for j in range(1,len(part)-1)])
            if len(remaining)<3:
                break
        if len(remaining)<3:
            continue
        projected=Polygon(remaining[:,:2]).area
        three_d=trimesh.triangles.area(np.array([remaining[[0,j,j+1]] for j in range(1,len(remaining)-1)])).sum()
        if three_d<1e-9:
            continue
        area+=projected
        removed.append(i)
        kept=[t for t in outside if trimesh.triangles.area(t[None])[0]>1e-9]
        fragments.extend(kept)
        parents.extend([i]*len(kept))
    new=assembled(np.asarray(fragments).reshape(-1,3)).reshape(-1,3,3)
    return np.array(removed,dtype=int), new, np.array(parents,dtype=int), area

def main():
    source = decode(NATIVE, lambda n: n in {HOST, WALL, HOST+"-roof-finish", "Collision-"+HOST, "r03_c05_ground"})
    north = local(source[WALL])
    with NATIVE.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    angle = np.linspace(np.pi, 0, 49)
    x = CENTER + width/2*np.cos(angle)
    z = threshold - ORIGIN[1] + SPRING + RISE*np.sin(angle)
    arc = np.column_stack((x,z))
    profile = Polygon(np.vstack(([x[0], threshold-ORIGIN[1]], arc, [x[-1], threshold-ORIGIN[1]])))
    assert profile.is_valid and profile.exterior.is_simple
    # High-resolution finish assigns a few vertical mouth triangles to the roof layer.
    # Cut only triangles intersecting the bounded aperture and keep all other source faces.
    patches={}
    originals=[]
    patched=[]
    removed_area=0.
    for role,node in [("wall",WALL),("roof",HOST+"-roof-finish"),("shell",HOST)]:
        original=source[node]
        removed,replacements,parents,area=subtract_aperture(original,profile)
        keep=np.ones(len(original),dtype=bool)
        keep[removed]=False
        if role=="roof":
            assert np.max(abs(trimesh.triangles.normals(original[removed])[0][:,1]))<.20
        originals.append(original)
        patched.append(np.concatenate((original[keep],replacements)))
        patches["removed_"+role+"_faces"]=removed
        patches["replacement_"+role+"_faces"]=replacements
        patches["replacement_"+role+"_parent_indices"]=parents
        if len(parents):
            source_faces=original[parents]
            flat_faces=np.repeat(source_faces,3,axis=0)
            bary=trimesh.triangles.points_to_barycentric(flat_faces,replacements.reshape(-1,3),method="cross")
            np.testing.assert_allclose(np.einsum("nij,ni->nj",flat_faces,bary),
                                       replacements.reshape(-1,3),rtol=0,atol=1e-7)
            assert np.min(bary)>-1e-6 and np.max(bary)<1+1e-6
        removed_area+=area
    assert removed_area>12.0
    old_wall=raw(np.concatenate(originals))
    context=raw(np.concatenate(patched))

    # Three stepped, watertight bands. Offsets are inferred relief based on the two ground views.
    pieces={}
    for i,(inner,outer,front) in enumerate([(0,.17,-.13),(.17,.43,-.08),(.43,.78,-.10)]):
        # Extrude through the host plane for a backed trim component.
        section=Polygon(np.vstack((arc+[0,inner], (arc+[0,outer])[::-1])))
        ring=trimesh.creation.extrude_polygon(section,-front+.035,engine="earcut")
        ring.apply_translation([0,ORIGIN[1],front])
        ring.vertices=assembled(ring.vertices)
        assert ring.is_volume and ring.is_winding_consistent
        pieces[f"molding-{i+1}"]=colored(ring,APPEARANCE["molding"])

    opening = np.asarray(profile.exterior.coords)
    tunnel = returns(WALL_FRAME,opening,.01,-DEPTH,"stucco")
    # The dedicated brick floor owns the bottom plane.
    tunnel.update_faces(~np.all(np.isclose(tunnel.triangles[:,:,1],threshold-ORIGIN[1]),axis=1))
    tunnel.remove_unreferenced_vertices()
    pieces["soffit"]=colored(tunnel,APPEARANCE["soffit"])
    shadow = panel(WALL_FRAME,profile,-DEPTH,"stucco")
    pieces["interpretive-backing"]=colored(shadow,APPEARANCE["backing"])
    brick = raw(assembled(np.array([
        [[x[0],threshold,-.035],[x[0],threshold,DEPTH],[x[-1],threshold,DEPTH]],
        [[x[0],threshold,-.035],[x[-1],threshold,DEPTH],[x[-1],threshold,-.035]],
    ]).reshape(-1,3)).reshape(-1,3,3))
    pieces["brick-floor"]=colored(brick,APPEARANCE["brick_floor"])
    pieces["wall-with-opening"]=colored(context,APPEARANCE["wall"])

    # The removed upper kit exposed its procedural recess above the arch.
    # Back only the uncovered spandrel inside its decoded bounds.
    recess_bounds=box(-.49,104.87-ORIGIN[1],1.16,106.65-ORIGIN[1])
    local_faces=WALL_FRAME.project(context.triangles.reshape(-1,3)).reshape(-1,3,3)
    on_front=np.max(np.abs(local_faces[:,:,2]),axis=1)<.017
    front_union=union_all([p for t in local_faces[on_front]
                           if (p:=Polygon(t[:,:2])).area>1e-9 and p.intersects(recess_bounds)])
    infill=recess_bounds.difference(front_union.union(profile))
    assert .05<infill.area<2.0, infill.area
    pieces["spandrel-backing"]=colored(panel(WALL_FRAME,infill,-.014,"stucco"),APPEARANCE["wall"])

    selected = []
    all_modules = []
    for key,text in streamed_values(NATIVE,{"LocalFacadePlacements","FacadeBatches"}):
        data=json.loads(text)
        for row in data["modules"] if key[0]=="LocalFacadePlacements" else data:
            if row["feature"] != "w24025424":
                continue
            all_modules.append(row["id"])
            if row["id"] in SUPPRESS:
                selected.append(row)
    assert sorted(row["id"] for row in selected) == sorted(SUPPRESS), selected
    assert abs(local(np.asarray(selected[0]["xyz"]))[2]) < .12
    assert abs(local(np.asarray(selected[0]["xyz"]))[0]-CENTER) < width/2

    root,payload,arrays,images,meta=studio_preview.preview_document("Stephens Hall north arch",.28)
    meta["sources"]=[{"file":NATIVE.name,"sha256":digest}]
    extents=[]
    for name, mesh in pieces.items():
        extents.extend(studio_preview.pack_node(np.eye(4),mesh,{"vertex_colors":mesh.visual.vertex_colors},
                                                np.zeros(3),.28,arrays,images,meta,name,None))
    output=HERE/"Stephens Hall north arch.rbxlx"
    studio_preview.write_preview(root,payload,meta,extents,output)
    replay=decode(output,lambda name:True)
    max_decode_error=max(float(np.max(abs(replay[name]-mesh.triangles))) for name,mesh in pieces.items())
    assert max_decode_error<4e-6
    before_wall=raw(local(old_wall.triangles))
    after_wall=raw(local(replay["wall-with-opening"]))
    after=raw(local(np.concatenate(list(replay.values()))))
    packed_ground=raw(local(source["r03_c05_ground"]))
    def mouth_rays(offsets, level):
        return [[CENTER+u,threshold+level,-1.] for u in offsets]
    openings=mouth_rays(np.linspace(-1.8,1.8,13),1.7)
    orig_hits=first(before_wall,openings,[0,0,1])[:,2]
    collision_hits=first(raw(local(source["Collision-"+HOST])),openings,[0,0,1])[:,2]
    assert np.all(abs(collision_hits)<.02)
    new_hits=first(after,openings,[0,0,1])[:,2]
    wall_hits=first(after,mouth_rays([-2.36,2.40],2.4),[0,0,1])[:,2]
    arch_hits=first(after,mouth_rays([0],4.1),[0,0,1])[:,2]
    floor=first(after,[[CENTER,threshold+1,d] for d in (.05,.5,1.,2.,3.)],[0,-1,0])[:,1]
    ground=first(packed_ground,[[CENTER,110,-1.5]],[0,-1,0])[0,1]
    assert np.count_nonzero(np.isfinite(orig_hits)&(abs(orig_hits)<.03))>=9
    np.testing.assert_allclose(new_hits,DEPTH,rtol=0,atol=1e-5)
    assert np.max(abs(wall_hits))<.02 and -.15<arch_hits[0]<-.06
    np.testing.assert_allclose(floor,threshold,rtol=0,atol=1e-5)
    assert threshold-ground>4.0
    samples_in=curve.copy()
    predicted=SPRING+RISE*np.sqrt(np.maximum(0,1-(2*samples_in[:,0]/width-1)**2))
    photo_rmse=float(np.sqrt(np.mean((predicted-samples_in[:,1])**2)))

    np.savez_compressed(HERE/"patch.npz", **patches,
                        **{name:mesh.triangles for name,mesh in pieces.items() if name!="wall-with-opening"})
    result={
        "status":"offline-graded visual fragment; hold for approach elevation and collision integration",
        "source_native":str(NATIVE),"source_native_sha256":digest,"meters_per_stud":.28,
        "host_wall_node":WALL,"host_face_index_order":"Geometry keys in manifest order, sorted chunk names within key",
        "reference_sources":{
            "appearance_fit":["https://odac.berkeley.edu/wayfinding/campus-buildings/stephens-hall","capture date unreported","c6f849d0a5487db8ea.jpg"],
            "appearance_holdout":["https://news.berkeley.edu/2024/06/11/unprecedented-campus-construction-marked-carol-christs-chancellorship/","published 2024-06-11; capture date unconfirmed","https://news.berkeley.edu/wp-content/uploads/2024/06/Stephens-Hall.jpg"],
            "plan":["https://digicoll.lib.berkeley.edu/record/265183","Humanities and Social Sciences Space Plan, early 1980s, PDF pages 56–58; printed IV 7.4–7.6"],
            "lower_floor_crosscheck":["https://bibliopolitica.org/item/CSL00025.html","catalogued 1996?; arch is on second floor"],
            "placement":["https://www.openstreetmap.org/way/311059210","north entrance at node 8140241465 and center shifted within photographed bay","https://www.openstreetmap.org/way/24025424"],
            "primary_lidar":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
            "holdout_lidar":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
        },
        "observations":{
            "visible":"Rounded shallow arch, several projecting molding courses merging into the jambs, vault, brick paving and doors in the passage. 2024 view also shows a balustrade, piers and lettering.",
            "plan_controls_px":{"opening_x":[426,479],"scale_x":[916,1101],"scale_ft":50},
            "plan_aperture_estimate_m":width,"primary_2021_low_surface_return_count":int(control.sum()),
            "class2_crosscheck":ground_support,
            "threshold_interpretation":"The dense, level, low return band between 0.3 and 3 m in front of the projected portal is interpreted as the photographed elevated approach. EPT class-2 ground ends farther north and is much lower. The actual sill was not observed in a total-station survey.",
            "threshold_navd88_m":threshold,"photo_curve_fit_rmse_m":photo_rmse,
            "photo_rectified_crown_navd88_m":threshold+float(crown[1]),
        },
        "independent_checks":{
            "plan_north_wing_span_m":span,"mapped_span_m":mapped_span,"absolute_span_difference_m":abs(span-mapped_span),
            "2018_low_surface_return_count":int(holdout.sum()),"2018_approach_height_navd88_m":q18[holdout,1].tolist(),
            "2018_median_minus_2021_fit_m":float(np.median(q18[holdout,1])-threshold),
            "2024_photo_seen":"Confirms multiple courses and crown above jamb shoulders, with a similarly shallow rounded segment. Oblique and cropped before the threshold, so no independent absolute crown height.",
        },
        "assumptions":{
            "horizontal_center_shift_m":CENTER,"apparent_spring_height_m":SPRING,
            "rise_above_spring_m":RISE,"molding_section_offsets_m":[.17,.43,.78],
            "molding_projection_m":[.13,.08,.10],
            "reconstructed_near_segment_m":DEPTH,"color_basis":"visual interpretation; reference-only photographic pixels were not embedded",
            "backing":"Dark closure at 3.30 m to avoid implying a defensible reconstruction of the whole passage. Intended only for this visual fragment.",
        },
        "unobserved_or_excluded":["Southern mouth and stairs","Full vault profile and relief depth","Individual ribs, doors, fixtures and lettering","Balustrade and setback over arch","Full surrounding approach and its terrain correction"],
        "replacement":{
            "cut_area_m2":removed_area,"ideal_opening_area_m2":profile.area,
            "spandrel_infill_area_m2":infill.area,
            "cut_wall_faces":len(patches["removed_wall_faces"]),
            "cut_vertical_faces_in_roof_finish":len(patches["removed_roof_faces"]),
            "cut_shell_faces":len(patches["removed_shell_faces"]),
            "untouched_wall_faces":len(source[WALL])-len(patches["removed_wall_faces"]),
            "original_roof_faces_retained":len(source[HOST+"-roof-finish"])-len(patches["removed_roof_faces"]),
            "collision_proxy":"Retain exact packed host proxy for this visual candidate. It blocks the reconstructed mouth; source topology also failed welded native volume precheck.",
            "suppress_exact_module_ids":sorted(row["id"] for row in selected),
            "suppression_checks":"See legacy-check.txt. Lower kit covers the opening (101.273–102.980 m). Upper kit overlaps the projecting crown courses (104.907–106.614 m). Nearby side-wall kits are beyond x=-2.009 and at least 1.016 m in front of the portal." ,
            "host_modules_preserved": len(all_modules)-len(selected),
            "patch":"patch.npz provides assembled-metre triangles and source parent indices for interpolation of legacy UV, color and normals. The local native preview uses simplified tint on the surrounding host faces.",
        },
        "native_grade":{
            "packed_native":str(output.relative_to(HERE)),"max_native_coordinate_roundtrip_error_m":max_decode_error,
            "retained_collision_proxy_near_face_hits":int(np.count_nonzero(abs(collision_hits)<.02)),
            "before_aperture_near_face_hits":int(np.count_nonzero(np.isfinite(orig_hits)&(abs(orig_hits)<.03))),
            "aperture_ray_count":len(orig_hits),
            "after_first_hits_on_recess_backing":int(np.isfinite(new_hits).sum()),
            "recess_range_m":[float(new_hits.min()),float(new_hits.max())],
            "adjacent_legacy_wall_ray_depths_m":wall_hits.tolist(),
            "molding_ray_depth_m":arch_hits.tolist(),
            "floor_heights_navd88_m":floor.tolist(),
            "packed_approach_navd88_m_at_depth_minus_1_5":float(ground),
            "packed_approach_below_2021_threshold_m":float(threshold-ground),
        },
    }
    (HERE/"review.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["native_grade"],indent=2))

if __name__=="__main__":
    main()
