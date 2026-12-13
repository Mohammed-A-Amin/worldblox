"""Build and grade a bounded Hearst Mining south-front replacement from packed geometry."""
import base64
from collections import defaultdict
from hashlib import file_digest
import json

import numpy as np
from PIL import Image, ImageDraw
import shapely
from shapely.geometry import Polygon, LineString, box
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once
from build_pilot import package
from measure import AXIS, END, H, HERE, MAIN_CORNERS, MID, ORIGIN, OUT, START, TRACES, WIDTH, homography, project

BUILD=HERE.parent.parent/"ground-photo-campus"
FEATURE="w24024353"
HOST_SHA="0dbefd425e4055729cfe146a7baf211e34f7d677cd9a676c5aa179a4376dd955"
HOST="r00_c05_w24024353_0_0_0_building"
WALL=HOST+"-wall-finish"
EDGES={FEATURE+"-0-9",FEATURE+"-0-10"}
SILL=107.14-ORIGIN[1]
HEIGHT=9.6
BACK=-.76
# The patch ends at the two outer returns and between the packed third and fourth procedural rows.
BOTTOM, TOP = 49.93, 61.0
CUT=box(0,BOTTOM,WIDTH,TOP)
BEND=float((MID-START)@AXIS)
BEND_DEPTH=float((MID-START)@OUT)
HALVES=(box(-100,-100,BEND,200),box(BEND,-100,200,200))
COLORS={"granite":[193,189,175,255],"moulding":[210,205,188,255],
        "reveal":[133,126,112,255],"glass":[48,53,54,255],"bronze":[100,77,54,255],
        "wood":[126,84,49,255]}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def decode(path, selector):
    manifest=json.loads(next(v for _,v in streamed_values(path,{"manifest"})))
    assert manifest["metersPerStud"]==.28
    keys={m["key"]:m for m in manifest["meshes"] if selector(m["node"])}
    packets=defaultdict(list)
    for (_,key,index),text in streamed_values(path,{"Geometry"},keys=keys):
        packets[key].append((index,text))
    triangles=defaultdict(list)
    for key,info in keys.items():
        encoded="".join(value for _,value in sorted(packets[key]))
        columns=geometry_columns(info,base64.b64decode(encoded,validate=True))
        xyz=(columns[0].astype(float)+info["center"])*manifest["metersPerStud"]
        rgba=columns[3] if len(columns)==4 else np.tile([193,189,175,255],(*xyz.shape[:2],1))
        triangles[info["node"]].append(np.concatenate([xyz,rgba,columns[2]],axis=-1))
    return {node:np.concatenate(parts) for node,parts in triangles.items()}


def mesh(triangles):
    vertices=triangles[:,:,:3].reshape(-1,3)
    colors=np.clip(triangles[:,:,3:7].reshape(-1,4).round(),0,255).astype("uint8")
    return trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),
                           vertex_colors=colors,process=False)


def world(points, relief=0.):
    s,y=np.asarray(points).T
    wall=np.interp(s,[0,BEND,WIDTH],[0,BEND_DEPTH,0])
    xz=START+s[:,None]*AXIS+(wall+relief)[:,None]*OUT
    return np.column_stack([xz[:,0],y,xz[:,1]])


def local(points):
    delta=points[..., [0,2]]-START
    return np.stack([delta@AXIS,points[...,1],delta@OUT],axis=-1)


def flat(geometry,depth):
    result=[]
    for half in HALVES:
        for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(geometry.intersection(half))):
            points=np.asarray(tri.exterior.coords)[:3]
            if np.linalg.det(points[1:]-points[0])<0:
                points=points[::-1]
            result.append(world(points,depth))
    return result


def strip(ring,front,back):
    points=np.asarray(ring)
    faces=[]
    for p,q in zip(points[:-1],points[1:],strict=True):
        segments=[p,q]
        if min(p[0],q[0])<BEND<max(p[0],q[0]):
            point=p+(q-p)*(BEND-p[0])/(q[0]-p[0])
            segments.insert(1,point)
        for a,b in zip(segments[:-1],segments[1:],strict=True):
            c,d=world([a,b],front)
            e,f=world([a,b],back)
            faces.extend([[c,e,d],[d,e,f]])
    return faces


def clip(poly,values,keep_inside):
    output=[]
    for i,p in enumerate(poly):
        q=poly[i-1]
        a,b=values[i],values[i-1]
        keep=a>=0 if keep_inside else a<=0
        prior=b>=0 if keep_inside else b<=0
        if keep != prior:
            output.append(q+(p-q)*b/(b-a))
        if keep:
            output.append(p)
    return np.asarray(output)


def cut_wall(triangles):
    """Remove legacy fronts and their inset returns in a shallow prism, preserving RGB and winding."""
    removed=0
    residual=[]
    for tri in triangles:
        points=local(tri[:,:3])
        if (points[:,2].max()<-.66 or points[:,2].min()>.09 or points[:,0].max()<=.0002
                or points[:,0].min()>=WIDTH-.0002 or points[:,1].max()<=BOTTOM or points[:,1].min()>=TOP):
            residual.append(tri)
            continue
        poly=tri
        outside=[]
        for axis,at,sign in [(0,.0002,1),(0,WIDTH-.0002,-1),(1,BOTTOM,1),(1,TOP,-1),(2,-.66,1),(2,.09,-1)]:
            values=sign*(local(poly[:,:3])[:,axis]-at)
            outside.append(clip(poly,values,False))
            poly=clip(poly,values,True)
            if len(poly)<3:
                break
        if len(poly)<3:
            residual.append(tri)
            continue
        removed+=1
        for part in outside:
            residual.extend(np.asarray([part[0],part[i],part[i+1]]) for i in range(1,len(part)-1))
    out=np.asarray(residual)
    keep=trimesh.triangles.area(out[:,:,:3])>1e-10
    return out[keep],removed


def openings():
    mouths=[]
    for trace in TRACES:
        shape=project(H,trace)
        shape[:,1]=SILL+shape[:,1]*HEIGHT
        shape[[0,-1],1]=SILL
        p=Polygon(shape)
        assert p.is_valid and CUT.contains(p.buffer(.18))
        mouths.append(shapely.orient_polygons(p))
    return mouths


def add_patch(scene,mouths):
    parts=defaultdict(list)
    rings=[p.buffer(.25,join_style="mitre").intersection(box(0,SILL,WIDTH,TOP)) for p in mouths]
    shell=CUT.difference(shapely.union_all(rings))
    parts["granite"].extend(flat(shell,0))
    for i,(mouth,outer) in enumerate(zip(mouths,rings,strict=True)):
        parts["moulding"].extend(flat(outer.difference(mouth),.045))
        outer_edge=outer.boundary.difference(mouth.boundary)
        for line in shapely.get_parts(outer_edge):
            parts["moulding"].extend(strip(line.coords,.045,0))
        parts["reveal"].extend(triangle[::-1] for triangle in strip(mouth.exterior.coords,.045,BACK))
        x0,_,x1,high=mouth.bounds
        x=(x0+x1)/2
        door=box(x-.99,SILL,x+.99,SILL+3.74)
        backing=mouth.difference(door) if i==1 else mouth
        parts["glass"].extend(flat(backing,BACK))
        if i==1:
            parts["wood"].extend(flat(door,BACK))
        lintel=SILL+4.45
        # The photo shows two pale columns and a layered lintel in each large opening.
        for width,y0,y1,depth in [(3.75,lintel-.35,lintel,.02),
                                  (3.95,lintel,lintel+.19,.085),
                                  (4.08,lintel+.19,lintel+.28,.125)]:
            beam=box(x-width/2,y0,x+width/2,y1).intersection(mouth)
            parts["moulding"].extend(flat(beam,depth))
            parts["moulding"].extend(strip(beam.exterior.coords,depth,-.43))
        for center in (x-1.44,x+1.44):
            for y0,y1,r in [(SILL,SILL+.18,.23),(SILL+.18,lintel-.58,.145),
                           (lintel-.58,lintel-.35,.21)]:
                column=trimesh.creation.cylinder(radius=r,height=y1-y0,sections=16)
                column.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
                column.apply_translation(world([[center,(y0+y1)/2]],-.28)[0])
                parts["moulding"].extend(column.triangles)
        for fraction in (.10,.34,.50,.66,.90):
            station=x0+(x1-x0)*fraction
            end=SILL+3.74 if i==1 and abs(station-x)<.99 else SILL
            divider=box(station-.033,end,station+.033,lintel).intersection(mouth)
            parts["bronze"].extend(flat(divider,BACK+.019))
        for level in (.25,.49,.73):
            cross=box(x0,SILL+4.1*level-.025,x1,SILL+4.1*level+.025)
            if i==1:
                cross=cross.difference(door)
            parts["bronze"].extend(flat(cross.intersection(mouth),BACK+.022))
        fan_origin=np.array([x,lintel+.25])
        for angle in np.deg2rad([18,39,62,90,118,141,162]):
            tip=fan_origin+8*np.array([np.cos(angle),np.sin(angle)])
            mullion=LineString([fan_origin,tip]).buffer(.031,cap_style="flat").intersection(mouth)
            parts["bronze"].extend(flat(mullion,BACK+.026))
        if i==1:
            parts["bronze"].extend(flat(box(x-.026,SILL,x+.026,SILL+3.74),BACK+.025))
    for name,faces in parts.items():
        xyz=np.asarray(faces)
        rgba=np.broadcast_to(COLORS[name],(*xyz.shape[:2],4))
        assert (trimesh.triangles.area(xyz)>1e-12).all(), name
        scene.add_geometry(mesh(np.concatenate([xyz,rgba],axis=-1)),node_name="HearstMining-"+name)


def place_modules(path):
    rows=[]
    for (kind,*_),payload in streamed_values(path,{"FacadeBatches","LocalFacadePlacements"}):
        entries=json.loads(payload)
        if kind=="LocalFacadePlacements":
            entries=entries["modules"]
        rows.extend(row for row in entries if row["feature"]==FEATURE)
    return rows


def transformed(kit,row):
    x,y,z=kit[:,:,:3].transpose(2,0,1)
    a,b=row["along"]
    x=x*row.get("widthScale",1)
    y=y*row.get("heightScale",1)
    z=z*row.get("depthScale",1)
    return np.stack([a*x-b*z,y,b*x+a*z],axis=-1)+row["xyz"]


def hit_depth(tris,xy):
    surface=trimesh.util.concatenate([mesh(np.concatenate([t,np.zeros((*t.shape[:2],4))],axis=-1)) for t in tris])
    eye=world(xy,4.)
    directions=np.tile([-OUT[0],0.,-OUT[1]],(len(xy),1))
    hits,indices,_=surface.ray.intersects_location(eye,directions,multiple_hits=False)
    result=np.full(len(xy),np.nan)
    result[indices]=4+(hits[:,[0,2]]-eye[indices,:][:,[0,2]])@OUT
    return result


HOLDOUT_CORNERS=[[474,254],[1169,270],[1172,525],[476,528]]
HOLDOUT_RINGS=[
 [[580,527],[580,360],[584,335],[598,315],[620,302],[649,298],[675,304],[697,323],[709,346],[712,372],[714,527]],
 [[773,526],[772,367],[777,344],[791,323],[812,308],[836,303],[860,309],[880,325],[894,346],[900,373],[900,526]],
 [[957,525],[957,369],[964,345],[977,326],[996,313],[1017,308],[1037,313],[1056,326],[1067,344],[1074,368],[1076,525]],
]


def grade_photo(mouths):
    mapping=homography([[0,1],[WIDTH,1],[WIDTH,0],[0,0]],HOLDOUT_CORNERS)
    image=Image.open(HERE/"holdout.jpg").convert("RGB")
    draw=ImageDraw.Draw(image)
    result=[]
    for mouth,trace in zip(mouths,HOLDOUT_RINGS,strict=True):
        outline=np.asarray(mouth.exterior.coords).copy()
        outline[:,1]=(outline[:,1]-SILL)/HEIGHT
        projected=project(mapping,outline)
        p,q=Polygon(projected),Polygon(trace)
        draw.line([tuple(xy) for xy in projected],fill="#24ffb4",width=3)
        draw.line([tuple(xy) for xy in [*trace,trace[0]]],fill="#ffb03e",width=2)
        result.append({"iou":p.intersection(q).area/p.union(q).area,
                       "outline_hausdorff_px":p.hausdorff_distance(q),
                       "roof_of_arch_delta_px":min(projected[:,1])-q.bounds[1]})
    image.save(HERE/"holdout-overlay.jpg")
    return result


def survey_grade():
    result={}
    for name in ("primary","heldout"):
        p=np.load(HERE/(name+".npz"))["points"]
        xyz=p[:,[0,2,1]]-ORIGIN
        s,y,d=local(xyz).T
        landing=y[(s>12)&(s<16)&(d>.25)&(d<.8)&(y>49.8)&(y<50.35)]
        plaza=y[(s>12)&(s<16)&(d>4.3)&(d<5.6)&(y>47)&(y<49.1)]
        result[name]={"landing_count":len(landing),"landing_navd88_m":float(np.median(landing)+ORIGIN[1]),
                   "plaza_count":len(plaza),"plaza_navd88_m":float(np.median(plaza)+ORIGIN[1])}
    return result


def main():
    source=read_manifest(BUILD)
    np.testing.assert_allclose(source["assembled_origin_east_up_south_m"],ORIGIN)
    host=once(BUILD)
    assert digest(host)==HOST_SHA, "Packed host differs from the registered source"
    rows=place_modules(host)
    kit_names={row["kit"] for row in rows}
    data=decode(host,lambda node:FEATURE in node or node in {"Kit-"+k for k in kit_names})
    removed=[row for row in rows if row["wall"] in EDGES and
             row["kit"] not in {"BaseCourse","Cornice"} and
             local(transformed(data["Kit-"+row["kit"]],row))[:,:,1].max()>BOTTOM and
             local(transformed(data["Kit-"+row["kit"]],row))[:,:,1].min()<TOP]
    suppress={row["id"] for row in removed}
    kept=[row for row in rows if row["id"] not in suppress]
    cut, changed=cut_wall(data[WALL])
    np.savez_compressed(HERE/"wall-remainder.npz",positions=cut[:,:,:3],
                        packed_uv=cut[:,:,7:9],packed_rgba=cut[:,:,3:7])
    assert 0<changed<len(data[WALL])
    scene=trimesh.Scene()
    for node in data:
        if FEATURE in node and not node.startswith("Collision"):
            scene.add_geometry(mesh(cut if node==WALL else data[node]),node_name=node)
    mouths=openings()
    patch=trimesh.Scene()
    add_patch(patch,mouths)
    (HERE/"entrance-patch.glb").write_bytes(patch.export(file_type="glb"))
    for node in patch.graph.nodes_geometry:
        _,name=patch.graph[node]
        scene.add_geometry(patch.geometry[name],node_name=node)
    (HERE/"hearst-mining.glb").write_bytes(scene.export(file_type="glb"))
    xyz=world([[WIDTH/2,51.5],[WIDTH/2,55.]],np.array([21.,0.]))/.28
    view={"id":"Hearst Mining south entrance","eye":xyz[0].tolist(),"target":xyz[1].tolist(),"fov":56}
    place=package(scene,"Hearst Mining south entrance - offline candidate",HERE,
                  {k:mesh(data["Kit-"+k]) for k in sorted({row["kit"] for row in kept})},kept,[view],HOST_SHA,
                  collision_proxies={HOST:(np.eye(4),mesh(data["Collision-"+HOST]))})
    after=decode(place,lambda node:FEATURE in node or node.startswith("HearstMining"))
    collision="Collision-"+HOST
    collision_error=np.max(abs(after[collision][:,:,:3]-data[collision][:,:,:3]))
    assert collision_error<1e-5
    before_tris=[v[:,:,:3] for k,v in data.items() if FEATURE in k and k!=collision]
    before_tris.extend(transformed(data["Kit-"+row["kit"]],row) for row in rows)
    after_tris=[v[:,:,:3] for k,v in after.items() if k!=collision]
    after_tris.extend(transformed(data["Kit-"+row["kit"]],row) for row in kept)
    assert all((trimesh.triangles.area(t)>1e-12).all() for node,t in
               ((name,values[:,:,:3]) for name,values in after.items() if name.startswith("HearstMining")))
    assert len(trimesh.load(HERE/"hearst-mining.glb",force="scene").geometry)==len(scene.geometry)
    # Grade the installed mouth from edge segments on the front of the packed reveal.
    reveal=local(after["HearstMining-reveal"][:,:,:3])
    wall_depth=np.interp(reveal[:,:,0],[0,BEND,WIDTH],[0,BEND_DEPTH,0])
    lines=[]
    for face,depth in zip(reveal,reveal[:,:,2]-wall_depth,strict=True):
        front=face[abs(depth-.045)<1e-5,:2]
        if len(front)==2:
            lines.append(LineString(front.round(5)))
    packed_mouths=sorted(shapely.get_parts(shapely.polygonize(lines)),key=lambda p:p.centroid.x)
    assert len(packed_mouths)==3 and all(p.is_valid for p in packed_mouths)
    assert max(p.hausdorff_distance(q) for p,q in zip(mouths,packed_mouths,strict=True))<1e-5
    probes=np.array([[p.representative_point().x,SILL+6.5] for p in mouths])
    before=hit_depth(before_tris,probes)
    candidate=hit_depth(after_tris,probes)
    assert np.all(candidate<-.69),candidate
    masonry=np.array([[s,y] for s in [1,9.9,17.7,25.7] for y in np.linspace(SILL+.2,TOP-.15,15)])
    masonry_before=hit_depth(before_tris,masonry)
    masonry_grade=hit_depth(after_tris,masonry)
    assert np.isfinite(masonry_grade).all() and np.max(abs(masonry_grade))<.01
    apertures=np.array([(s,y) for p in mouths for s in np.arange(p.bounds[0],p.bounds[2],.14)
                        for y in np.arange(SILL+.07,p.bounds[3],.14) if p.contains(shapely.Point(s,y))])
    aperture_depth=hit_depth(after_tris,apertures)
    assert np.isfinite(aperture_depth).all()
    seam=np.array([(s,y) for s in np.linspace(.08,WIDTH-.08,83)
                   for y in [TOP-.006,TOP+.006,BOTTOM-.006,BOTTOM+.006]])
    seam_after=hit_depth(after_tris,seam)
    seam_before=hit_depth(before_tris,seam)
    assert np.isfinite(seam_after[np.isfinite(seam_before)]).all()
    review={"status":"offline candidate with retained collision proxy","feature":FEATURE,
            "packed_host":str(host),"host_sha256":HOST_SHA,"meters_per_stud":.28,
            "input_wall_finish_node":WALL,"suppressed_placement_ids":sorted(suppress),
            "host_placements_before_after":[len(rows),len(kept)],"legacy_wall_triangles_clipped":changed,
            "main_photo":{"url":"https://odac.berkeley.edu/wayfinding/campus-buildings/hearst-memorial-mining-building",
                          "image_receipt":"accessibility-photos/receipt.json","capture_date":None,
                          "image_url":"https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/Hearst-Mining-Building.jpg?itok=S7A2RFDt",
                          "registration_controls_px":MAIN_CORNERS,
                          "sha256":digest(HERE.parent.parent/"accessibility-photos/a28ed7f145da47503f.jpg"),
                          "traces_px":TRACES,"normalized_to_meter_height":HEIGHT},
            "holdout_photo":{"url":"https://commons.wikimedia.org/wiki/File:Hearst_Memorial_Mining_Building_(Berkeley,_CA).JPG",
                             "date":"2009-04-26","credit":"Sanfranman59","license":"CC BY-SA 3.0",
                             "sha256":digest(HERE/"holdout.jpg"),
                             "registration_controls_px":HOLDOUT_CORNERS,"traces_px":HOLDOUT_RINGS,
                             "mouth_grade":grade_photo(packed_mouths)},
            "plan":{"url":"https://www.iitk.ac.in/nicee/wcee/article/1636.pdf#page=2",
                    "date":"2000 World Conference on Earthquake Engineering",
                    "registration":"Figure 1 second-floor center projection x=452–700 pixels registered to packed width. South opening span checks x=490–536,551–598,618–662.",
                    "mapped_central_width_m":WIDTH,"plan_registered_mouth_widths_m":[46*WIDTH/248,47*WIDTH/248,44*WIDTH/248],
                    "published_typical_wall_thickness_m":.762},
            "survey":survey_grade(),
            "survey_sources":{
                "primary":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
                "heldout":"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
                "reason":"Ground returns constrain the approach and sill. Aperture profiles and recess depths are unresolved by these airborne samples."},
            "observed":["Three tall arched openings separated by broad granite piers.",
                        "The central bay has double doors, the others glazing. All three have paired columns beneath a layered pale lintel and dark fanlights above.",
                        "The contemporary ground photograph and 2009 view both show the same three-bay organization.",
                        "The engineering drawing establishes the central projection and opening stations. The openings measured from the ground photograph are wider than the second-floor plan readings."],
            "assembly_frame":{"start_east_south_m":START.tolist(),"mid":MID.tolist(),"end":END.tolist(),
                              "origin_east_up_south_navd88_m":ORIGIN.tolist(),"sill_navd88_m":SILL+ORIGIN[1]},
            "mouth_bounds_station_local_height_m":[p.bounds for p in mouths],
            "native_grade":{"opening_ray_station_local_y_m":probes.tolist(),"before_first_hit_m":before.tolist(),
                            "after_first_hit_m":candidate.tolist(),"masonry_ray_count":len(masonry),
                            "masonry_before_max_abs_offset_m":float(np.nanmax(abs(masonry_before))),
                            "masonry_after_max_abs_offset_m":float(np.max(abs(masonry_grade))),
                            "collision_max_vertex_delta_m":float(collision_error),
                            "aperture_sweep_hit_count":int(np.isfinite(aperture_depth).sum()),
                            "aperture_sweep_ge_20cm_setback_count":int((aperture_depth<-.2).sum()),
                            "aperture_sweep_probe_count":len(apertures),
                            "seam_probe_count":len(seam),"seam_before_hits":int(np.isfinite(seam_before).sum()),
                            "seam_after_hits":int(np.isfinite(seam_after).sum())},
            "assumed":["Height rectification is scaled from near semicircular crowns, using the host-plan width.",
                       "The 0.76 m glass/door setback approximates published typical wall thickness; the entrance specific depth and joinery dimensions are unverified.",
                       "Colors, stylized glazing and molded profiles approximate the ground photos.",
                       "The packed wall bends slightly at the middle bay; new surfaces follow that bend."],
            "unobserved_or_unmodeled":["Side and rear elevations, interiors, fine stone carving, lettering, stair treads and any below-grade masonry are outside this replacement.",
                                       "No runtime or Studio check. The local preview substitutes flat colors for packed texture maps outside the patch. An integration should preserve original host textures and use the UV-bearing clipped remainder."],
            "artifacts":{"candidate":place.name,"mesh":"hearst-mining.glb","patch_only":"entrance-patch.glb","holdout_overlay":"holdout-overlay.jpg","wall_remainder_with_host_uv":"wall-remainder.npz"}}
    (HERE/"review.json").write_text(json.dumps(review,indent=2,allow_nan=False)+"\n")
    print(json.dumps(review["native_grade"],indent=2))


if __name__=="__main__":
    main()
