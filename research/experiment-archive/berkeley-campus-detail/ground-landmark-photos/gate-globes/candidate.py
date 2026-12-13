"""Prototype the two central Sather Gate lamps from fixed ground-photo controls and LiDAR."""

import base64
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import json

from benchmark_native import children_by_name, geometry_columns, once, read
from build_pilot import package
from worldblox.export import linear_colors, write_json

ROOT=Path("build/berkeley-campus-detail")
INPUT=ROOT/"refined"
OUTPUT=ROOT/"ground-landmark-photos/gate-globes"
SURVEY=Path("build/sather-gate-survey")
SCALE=.28
# Coordinates reference the 960 × 640 display derivative. Use the gap from the
# visible stone capitalization to the lantern finial as the vertical scale.
PHOTO=[{"pier":"east","cap_px":244,"finial_px":154,"globe_min_px":176,"globe_max_px":224},
       {"pier":"west","cap_px":286,"finial_px":210,"globe_min_px":228,"globe_max_px":266}]
STONE=(194,183,160)
BRONZE=(79,118,104)
TRIM=(126,159,140)


def selected_geometry(place, node):
    root = children_by_name(ET.parse(place).getroot())
    data = children_by_name(children_by_name(root["ReplicatedStorage"])["WorldbloxPreview"])
    meta = json.loads(data["manifest"].findtext("Properties/string[@name='Value']"))
    sources = children_by_name(data["Geometry"])
    parts = {}
    for info in meta["meshes"]:
        if info["node"] != node and not info["node"].startswith(node+"_globe_"):
            continue
        raw = base64.b64decode("".join(child.findtext("Properties/string[@name='Value']")
            for _,child in sorted(children_by_name(sources[info["key"]]).items())), validate=True)
        position, _, _, colors = geometry_columns(info, raw)
        parts[info["node"]] = ((position+info["center"])*SCALE, colors)
    return parts


def triangle_mesh(triangles,colors):
    p=triangles.reshape(-1,3)
    return trimesh.Trimesh(p,np.arange(len(p)).reshape(-1,3),
                           vertex_colors=colors.reshape(-1,4),process=False)


def color(mesh, rgba):
    mesh.visual.vertex_colors = linear_colors(np.array([[*rgba,255]],dtype=np.uint8))[0]
    return mesh


def frustum(a,b,y0,y1):
    corners=np.asarray([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
    x0, x1 = corners*a/2, corners*b/2
    vertices=np.vstack([np.c_[x0[:,0],np.full(4,y0),x0[:,1]],
                        np.c_[x1[:,0],np.full(4,y1),x1[:,1]]])
    return trimesh.Trimesh(vertices=vertices,faces=(),process=False).convex_hull


def body_parts(size, ycut, top, center_y, radius):
    h=5.16
    pedestal=[
        color(frustum(size*.90,size*1.15,ycut-.005,5.025),STONE),
        color(frustum(size*1.15,size*1.15,5.025,5.105),STONE),
        color(frustum(size*1.15,size,5.105,h),STONE),
    ]
    low=center_y-radius*.98
    high=center_y+radius*.98
    pedestal.extend([
        color(trimesh.creation.cylinder(.18,low-h+.07),BRONZE),
    ])
    pedestal[-1].apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    pedestal[-1].apply_translation([0,(h+low)/2,0])
    for angle in np.linspace(0,2*np.pi,4,endpoint=False):
        direction=np.array([np.cos(angle),0,np.sin(angle)])
        control=[direction*.38+[0,h,0],direction*.23+[0,h+.09,0],
                 direction*.13+[0,h+.22,0],direction*.13+[0,low-.025,0]]
        for start,end in zip(control,control[1:]):
            pedestal.append(color(trimesh.creation.cylinder(radius=.038,segment=[start,end],sections=10),BRONZE))
    glass=trimesh.creation.icosphere(subdivisions=3,radius=radius)
    glass.vertices[:,1]*=.98
    # Opaque blue-grey glass proxy. Do not embed image pixels or claim exact transmissivity.
    base=np.array([72.,90.,96.])
    light=np.clip((glass.vertices@np.array([-.25,.9,.28]))/radius,0,1)
    tint=np.c_[np.rint(base+light[:,None]*[23,29,31]).astype("u1"),np.full(len(light),255,dtype="u1")]
    glass.visual.vertex_colors=linear_colors(tint)
    ribs=[]
    for axis,angle in [([1,0,0],np.pi/2),([0,1,0],np.pi/2),(None,0)]:
        band=trimesh.creation.torus(radius,.029 if axis is None else .039,
                                   major_sections=48,minor_sections=8)
        if axis is not None:
            band.apply_transform(trimesh.transformations.rotation_matrix(angle,axis))
        band.vertices[:,1]*=.98
        ribs.append(color(band,TRIM))
    for obj in [glass,*ribs]:
        obj.apply_translation([0,center_y,0])
    finial=[color(trimesh.creation.cylinder(radius=.17,segment=[[0,high-.02,0],[0,high+.06,0]],sections=16),BRONZE),
            color(trimesh.creation.cylinder(radius=.085,segment=[[0,high+.035,0],[0,top-.09,0]],sections=12),TRIM),
            color(trimesh.creation.icosphere(subdivisions=2,radius=.060),TRIM)]
    finial[-1].vertices[:,1]*=1.50
    finial[-1].apply_translation([0,top-.085,0])
    return trimesh.util.concatenate(pedestal+ribs+finial),glass


def error(meshes, points):
    _, distance, _ = trimesh.util.concatenate(meshes).nearest.on_surface(points)
    return {"median_m":float(np.median(distance)),"p90_m":float(np.quantile(distance,.90)),
            "within_25cm":int(sum(distance<.25))}


def portal_hits(meshes, center, axis, cross, left, right):
    stations=np.linspace(left+1.25,right-1.25,21)
    north=np.array([axis[0],0,axis[1]])
    east=np.array([cross[0],0,cross[1]])
    eyes=center+stations[:,None]*east-north*2+[0,1.65,0]
    hits,which,_=trimesh.util.concatenate(meshes).ray.intersects_location(
        eyes,np.tile(north,(len(eyes),1)),multiple_hits=False)
    return int(sum(np.linalg.norm(hits.reshape(-1,3)-eyes[which],axis=1)<4))


def main():
    invoice=read(INPUT/"Generation evidence.json")
    gate=invoice["campus_refinement"]["sather_gate"]
    node=gate["node"]
    before, pigments=selected_geometry(once(INPUT),node)[node]
    origin=np.asarray(read(INPUT/"Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    frame=gate["frame"]
    ref=gate["ground_m"]
    center, axis, cross=[np.asarray(frame[k]) for k in ("center","axis","cross")]
    base=np.array([center[0],ref,center[1]])-origin
    rotation=np.eye(4)
    rotation[[0,2],0]=cross
    rotation[[0,2],2]=axis
    delta=before-base
    local=delta@rotation[:3,:3]
    transform=rotation.copy()
    transform[:3,3]=base
    pri=np.load(SURVEY/"primary-surface.npy")
    held=np.load(SURVEY/"older-surface.npy")
    pedestal_top=5.16
    summit=float(gate["piers"][0]["summit_m"])
    ycut=summit*12/17
    stone=(pigments==[169,159,141,255]).all(axis=(1,2))
    cut=stone&(local[:,:,1].min(axis=1)>ycut-1e-5)&(local[:,:,1].max(axis=1)>ycut+1e-5)
    assert cut.any() and np.min(local[cut,:,1])>4.9
    preserved=triangle_mesh(before[~cut],pigments[~cut])
    scene=trimesh.Scene()
    scene.add_geometry(preserved,node_name=node,geom_name=node)
    assembled=[preserved]
    measurements=[]
    independent=[]
    for pier,photo in zip(gate["piers"],PHOTO,strict=True):
        x0=float(pier["station_m"])
        lamp_cloud=pri[(abs(pri[:,0]-x0)<.78)&(abs(pri[:,1]+.25)<.64)
                       &(pri[:,2]>ref+6.8)&(pri[:,2]<ref+7.2)]
        assert len(lamp_cloud)>=6
        center_x,center_z=np.median(lamp_cloud[:,:2],axis=0)
        section=local[stone].reshape(-1,3)
        section=section[(abs(section[:,0]-x0)<.87)&(abs(section[:,1]-ycut)<1e-5)]
        size=np.clip(np.ptp(section[:,[0,2]],axis=0),.83,1.35)
        scale=(summit-pedestal_top)/(photo["cap_px"]-photo["finial_px"])
        globe_center=pedestal_top+(photo["cap_px"]-(photo["globe_max_px"]+photo["globe_min_px"])/2)*scale
        radius=(photo["globe_max_px"]-photo["globe_min_px"])*scale/2
        metal,glass=body_parts(size,ycut,summit,globe_center,radius)
        for label,mesh in (("metal",metal),("glass",glass)):
            mesh.apply_translation([center_x,0,center_z])
            mesh.apply_transform(transform)
            name=node+"_globe_"+photo["pier"]+"_"+label
            scene.add_geometry(mesh,node_name=name,geom_name=name)
            assembled.append(mesh)
        sample=held[(abs(held[:,0]-x0)<.78)&(abs(held[:,1]+.25)<.64)
                    &(held[:,2]>ref+5.16)&(held[:,2]<ref+7.2)]
        independent.append(np.c_[sample[:,0],sample[:,2]-ref,sample[:,1]])
        measurements.append({**photo,"lidar_finial_returns":len(lamp_cloud),
                             "horizontal_center_gate_m":[float(center_x),float(center_z)],
                             "photo_estimated_globe_diameter_m":2*radius,
                             "photo_estimated_globe_center_height_m":globe_center})
    points=trimesh.transform_points(np.vstack(independent),transform)
    before_mesh=triangle_mesh(before,pigments)
    grade={"sample_count":len(points),"before":error([before_mesh],points),"after":error(assembled,points)}
    left,right=(row["station_m"] for row in gate["piers"])
    pre=portal_hits([before_mesh],base,axis,cross,left,right)
    post=portal_hits(assembled,base,axis,cross,left,right)
    assert pre==post==0
    middle=base+np.array([cross[0],0,cross[1]])*((left+right)/2)
    eye=middle+np.array([axis[0],0,axis[1]])*17+[0,1.65,0]
    target=middle+[0,4.1,0]
    view={"id":"Sather Gate","eye":(eye/SCALE).tolist(),"target":(target/SCALE).tolist()}
    native=package(scene,"Sather Gate photo-fitted central lanterns",OUTPUT,{},[],[view],
                   invoice["studio_places"][0]["sha256"],walkable_nodes=[node])
    decoded=selected_geometry(native,node)
    np.testing.assert_allclose(decoded[node][0],before[~cut],atol=3e-6,rtol=0)
    for name,mesh in scene.geometry.items():
        if name!=node:
            np.testing.assert_allclose(decoded[name][0],mesh.triangles,atol=3e-6,rtol=0)
    old_scene=trimesh.Scene()
    old_scene.add_geometry(before_mesh,node_name=node)
    packed_scene=trimesh.Scene()
    for name,(xyz,rgba) in decoded.items():
        packed_scene.add_geometry(triangle_mesh(xyz,rgba),node_name=name)
    for label,render in (("before",old_scene),("photo-fitted",packed_scene)):
        (OUTPUT/(label+".glb")).write_bytes(render.export(file_type="glb"))
        write_json(OUTPUT/(label+".json"),{"eye":view["eye"],"target":view["target"],"id":label})
    write_json(OUTPUT/"gate-globes-receipt.json",{"built_from":invoice["studio_places"][0]["sha256"],
        "photo_source":"https://commons.wikimedia.org/wiki/File:Sather_Gate_-_University_of_California,_Berkeley_-_DSC04925.JPG",
        "portal_head_height_checks":{"before_blocked":pre,"after_blocked":post,"total_each":21},
        "retained_base_triangles":int((~cut).sum()),"removed_upper_pier_triangles":int(cut.sum()),
        "minimum_modified_height_above_ground_m":float(local[cut,:,1].min()),
        "photo_controls":measurements,"heldout_upper_pier_lidar":grade,
        "native_package":native.name,"clearance":"All original triangles below the capital and all arch tubes retained",
        "limitations":["Glass is represented with an opaque shaded material in the native preview",
                       "Finial and scroll shapes are approximate, as are the dimensions inferred from one photograph",
                       "Outer piers and details of the arch remain outside this candidate"]})


if __name__=="__main__":
    main()
