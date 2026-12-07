"""Construct the controlled Berkeley facade realism study and shared transfer operations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely import Polygon, box
import shapely
import trimesh

from build_pilot import BENCH, SCALE, kits, package
from campus_kits import expand
from worldblox.architectural_facade import WallFrame, material, panel, relief, storefront, upper_detail
from worldblox.architectural_materials import metric_uv, refined_kit, wall_role
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import store_glb, write_json
from worldblox.facade_support import wall_surface
from worldblox.grid import Grid

HERE=Path(__file__).resolve().parent
BERKELEY=HERE.parent
ARMS=("Baseline","Geometry","Materials","Both")
GIANNINI="Hearst and Giannini"
TELEGRAPH="Telegraph and Bancroft"
TARGETS={GIANNINI:("w24025042",),TELEGRAPH:("w37061256","w431330575")}


def read(path):
    return json.loads(path.read_text())


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def world_mesh(scene,node):
    matrix,key=scene.graph[node]
    mesh=scene.geometry[key].copy()
    mesh.apply_transform(matrix)
    return mesh


def house_nodes(scene,feature):
    return [node for node in scene.graph.nodes_geometry if ("_"+feature.replace(":","_")+"_") in node
            and node.endswith("_building")]


def wall_in(scene,wall):
    frame=WallFrame.from_edge(*wall["assembly_edge_m"])
    feature=wall["feature"]
    piece=wall["id"].rsplit("-",2)[1]
    token=f"_{feature.replace(':','_')}_{piece}_"
    candidate=[node for node in house_nodes(scene,feature) if token in node]
    host=trimesh.util.concatenate([world_mesh(scene,node) for node in candidate])
    return frame,wall_surface(host.triangles,frame.start,frame.start+frame.along*frame.length)


def measured_portal(recipe,manifest):
    """Transform pinned control geometry into the active geographic metre frame."""
    portal=read(BERKELEY/"giannini-portal/construction.json")
    construction=read(BERKELEY/"giannini-views/construction.json")
    toe=read(BERKELEY/"giannini-views/toe-fit.json")
    if source_hash(BERKELEY/"giannini-views/toe-fit.json")!=portal["toe_fit_sha256"]:
        raise ValueError("The surveyed portal's geographic fit changed")
    grid=Grid(manifest["bounds_wsen"])
    translation=np.array(recipe["origin_m"])

    def to_world(points):
        q=(np.asarray(points)@construction["world_axes"]+construction["world_origin"])*toe["world_refit_scale"]
        q=q@toe["world_refit_rotation"]+toe["world_refit_translation"]
        q[:,0],q[:,2]=grid.project(*Grid().lonlat(q[:,0],q[:,2]))
        return q-translation

    local_outline = (np.column_stack((portal["front_outer_poly_uv"],np.zeros(len(portal["front_outer_poly_uv"]))))
                     @portal["front_axes_local"] + portal["front_centroid_local"])
    outer=to_world(local_outline)
    axes=np.asarray(portal["front_axes_local"])
    center=np.asarray(portal["front_centroid_local"])
    windows={}
    for name,info in portal["openings"].items():
        back=(np.asarray(info["rear"])-center)@axes.T
        x0,y0,x1,y1=Polygon(back[:,:2]).bounds
        glass=Polygon(back[:,:2])
        bands=[]
        for band in info["observed_bands"]:
            if band["axis"]=="horizontal":
                strip=box(x0,band["edge0"],x1,band["edge1"])
            else:
                strip=box(band["edge0"],y0,band["edge1"],y1)
            for piece in shapely.get_parts(glass.intersection(strip)):
                if piece.geom_type=="Polygon" and piece.area>.0002:
                    xy=np.asarray(piece.exterior.coords)[:-1]
                    bands.append(to_world(np.c_[xy,np.full(len(xy),back[:,2].mean())]@axes+center))
        windows[name]={**{key:to_world(info[key]) for key in ("mouth","rear")},"bands":bands}
    matches=[]
    for wall in recipe["walls"]:
        if wall["feature"]!="w24025042":
            continue
        frame=WallFrame.from_edge(*wall["assembly_edge_m"])
        pos=frame.project(outer)
        if pos[:,0].min()>=0 and pos[:,0].max()<=frame.length and np.all(pos[:,2]>.03):
            matches.append((float(np.mean(pos[:,2])),wall,pos))
    if not matches:
        raise ValueError("The registered portal could not be attached to a mapped wall")
    _,wall,attachment=min(matches,key=lambda row:row[0])
    return wall,attachment,windows


def depth_plane(points):
    coeff=np.linalg.lstsq(np.c_[points[:,:2],np.ones(len(points))],points[:,2],rcond=None)[0]
    return lambda uv: uv@coeff[:2]+coeff[2]


def portal_meshes(scene,wall,points,registered):
    frame,support=wall_in(scene,wall)
    outline=Polygon(points[:,:2])
    if not support.buffer(.06).covers(outline):
        raise ValueError("Registered portal extends past the verified host wall")
    openings=[]
    for name, item in registered.items():
        mouth=frame.project(item["mouth"])
        rear=frame.project(item["rear"])
        if np.min(rear[:,2]) < .04:
            raise ValueError("The mapped wall would hide a registered opening backing")
        openings.append(dict(mouth=Polygon(mouth[:,:2]),rear=Polygon(rear[:,:2]),back_depth=depth_plane(rear),
                             kind="door" if name=="door" else "window"))
    parts=relief(frame,outline,openings,face_depth=depth_plane(points),back_depth=-.015,
                 wall_role="stone",reveal_role="cut_stone")
    glazing_bars=[]
    for name,item in registered.items():
        rear=frame.project(item["rear"])
        depth=depth_plane(rear)
        for band in item["bands"]:
            coords=frame.project(band)
            shape=Polygon(coords[:,:2]).intersection(Polygon(rear[:,:2]))
            if shape.area>.0002:
                built=panel(frame,shape,lambda uv:depth(uv)+.008,"metal")
                if built is not None:
                    glazing_bars.append(built)
    if glazing_bars:
        parts["metal"]=trimesh.util.concatenate(glazing_bars)
        parts["metal"].visual=trimesh.visual.TextureVisuals(material=material("metal"))
    boundaries={}
    for name, opening in zip(registered,openings,strict=True):
        # These world coordinates are the mouth edges consumed by the triangulator.
        shape=np.asarray(opening["mouth"].exterior.coords)[:-1]
        positions=frame.position(shape,depth_plane(points)(shape))
        boundaries[name]=positions.tolist()
    return [(f"fitted-portal-{role}",mesh,role) for role,mesh in parts.items()],outline,boundaries


def shops_meshes(scene,recipe,wall_ids,*,vary=False,streetscape=False):
    pieces,masks,shops=[],{},0
    surface_nodes=[n for n in scene.graph.nodes_geometry if n.endswith("_ground") or
                   any(f"_{k}_" in n for k in ("pavers","concrete","brick","asphalt","gravel"))]
    sidewalk={}
    for wall in recipe["walls"]:
        if wall["id"] not in wall_ids or wall["mapped_door_nodes"]:
            continue
        frame,support=wall_in(scene,wall)
        grade=wall["grade_m"]-recipe["origin_m"][1]
        tile=wall["tile"]
        if tile not in sidewalk:
            row,col=int(tile[1:3]),int(tile[5:7])
            neighbors={f"r{j:02}_c{i:02}" for j in range(max(0,row-1),row+2)
                       for i in range(max(0,col-1),col+2)}
            sidewalk[tile]=_world_mesh(scene,[n for n in surface_nodes if n[:7] in neighbors],np.zeros(3))

        def grade_at(stations):
            points=frame.position(np.column_stack((stations,np.zeros(len(stations)))),.54)
            return mesh_heights(sidewalk[tile],points[:,[0,2]])

        seed=int(hashlib.sha256(wall["id"].encode()).hexdigest()[:16],16) if vary else None
        built=storefront(frame,support,grade_at,seed=seed,streetscape=streetscape)
        for index,bay in enumerate(built or []):
            shops+=1
            masks.setdefault(wall["id"],[]).append(box(bay["start"],bay["bottom"],bay["end"],bay["top"]))
            for role,g in bay["modules"].items():
                pieces.append((f"fitted-shop-{wall['id']}-{index}-{role}",g,role))
        for index,mesh in enumerate(upper_detail(frame,support,[(.28,frame.length-.28)],grade)):
            pieces.append((f"fitted-trim-{wall['id']}-{index}",mesh,"stone"))
    return pieces,masks,shops


def replace_modules(placements,walls,masks,mesh_kits):
    frames={wall["id"]:WallFrame.from_edge(*wall["assembly_edge_m"])
            for wall in walls if wall["id"] in masks}
    remaining=[]
    for placement in placements:
        key=placement["wall"]
        if key in frames:
            p=frames[key].project([placement["xyz"]])[0,:2]
            bd=mesh_kits[placement["kit"]].bounds[:,:2]*[placement.get("widthScale",1),
                                                         placement.get("heightScale",1)]+p
            envelope=box(*bd.ravel())
            if any(shape.intersection(envelope).area>.004 for shape in masks[key]):
                continue
        remaining.append(placement)
    return remaining


def tint_shell(scene, targets, fitted_roles, *, roof_roles=None, recesses=None, cut_areas=None):
    roof_roles = roof_roles or {}
    visual=scene.copy()
    for node in sorted(scene.graph.nodes_geometry):
        transform,key=scene.graph[node]
        if node in fitted_roles:
            mesh=scene.geometry[key]
            visual.delete_geometry([key])
            visual.add_geometry(metric_uv(mesh,fitted_roles[node]),node_name=node,geom_name=node,transform=transform)
            continue
        if node not in targets:
            continue
        mesh=scene.geometry[key]
        roof = mesh.face_normals[:,1] > 1e-6 if node in roof_roles else np.zeros(len(mesh.faces),dtype=bool)
        side=np.abs(mesh.face_normals[:,1])<.32
        side &= ~roof
        if mesh.visual.kind=="texture" and (mesh.visual.material.name or "").startswith("roofs_"):
            # The roof atlas maps each wall face to one swatch coordinate.
            # A steep roof still has aerial UVs and must retain them.
            side &= np.ptp(mesh.visual.uv[mesh.faces],axis=1).max(axis=1) < 1e-7
        if not side.any() and not roof.any():
            continue
        visual.graph.transforms.remove_node(node)
        if np.any(~(side|roof)):
            keep=mesh.submesh([np.flatnonzero(~(side|roof))],append=True,repair=False)
            visual.add_geometry(keep,node_name=node,geom_name=node+"-retained",transform=transform)
        if side.any():
            facade=mesh.submesh([np.flatnonzero(side)],append=True,repair=False)
            if recesses is not None:
                from facade_detail import cut_openings
                prefix = node.rsplit("_",3)[0]+"_"
                if prefix in recesses:
                    facade,area = cut_openings(facade,transform,recesses[prefix])
                    cut_areas.append(area)
            mod=node+"-wall-finish"
            weathering = recesses is not None and targets[node] in {"stone","granite","brick","russet_brick","sand_brick"}
            visual.add_geometry(metric_uv(facade,targets[node],facade_detail=weathering),
                                node_name=mod,geom_name=mod,transform=transform)
        if roof.any():
            top=mesh.submesh([np.flatnonzero(roof)],append=True,repair=False)
            mod=node+"-roof-finish"
            visual.add_geometry(metric_uv(top,roof_roles[node]),node_name=mod,geom_name=mod,transform=transform)
    return visual


def digest_geometry(scene):
    triangles=np.concatenate([world_mesh(scene,n).triangles for n in scene.graph.nodes_geometry])
    quantized=np.rint(triangles.reshape(-1,9)*1e5).astype(np.int64)
    order=np.lexsort(quantized[:,::-1].T)
    return hashlib.sha256(quantized[order].astype("<i8").tobytes()).hexdigest()


def matched_views(base,frame,station,center_height,width,*,facade_depth=0.0):
    ground=_world_mesh(base,[n for n in base.graph.nodes_geometry if n.endswith("_ground")],np.zeros(3))
    blockers=trimesh.util.concatenate([world_mesh(base,n) for n in base.graph.nodes_geometry
                                      if n.endswith("_building") or "canopy" in n or "_tree" in n])
    result=[]
    target=frame.position([[station,center_height]],facade_depth+.1)[0]
    sampled=frame.position(np.c_[station+np.linspace(-.42,.42,7)*width,np.repeat(center_height,7)],
                           facade_depth+.1)
    # Start with a wide view, then trade some width for a clear walking viewpoint.
    for name,oblique in (("Across sidewalk",0.),("Corner",.62)):
        candidates=[]
        for distance_ratio in (.98,.84,.69,.60,.51):
            for offset_ratio in (0.,-.14,.14):
                distance=max(9,width*distance_ratio)+facade_depth
                offset=width*(oblique*distance_ratio+offset_ratio)
                first=frame.position([[station+offset,0]],distance)[0]
                y=mesh_heights(ground,first[None,[0,2]])[0]
                if not np.isfinite(y):
                    continue
                first[1]=float(y)+1.68
                rays=sampled-first
                expected=np.linalg.norm(rays,axis=1)
                directions=rays/expected[:,None]
                clear=np.ones(len(rays),dtype=bool)
                if len(blockers.faces):
                    hits,ids,_=blockers.ray.intersects_location(np.repeat(first[None,:],len(rays),axis=0),
                                                                directions,multiple_hits=False)
                    clear[ids]=np.linalg.norm(hits-first,axis=1)>=expected[ids]-.055
                forward=target-first
                forward/=np.linalg.norm(forward)
                right=np.cross(forward,[0.,1.,0.])
                right/=np.linalg.norm(right)
                up=np.cross(right,forward)
                half_fov=np.tan(np.deg2rad(55/2))
                in_view=(np.abs(directions@right)<1.1*half_fov*(directions@forward))&(
                    np.abs(directions@up)<half_fov*(directions@forward))
                # A fully blocked center is a much poorer evaluation camera.
                quality=(int(clear[3]),int(np.count_nonzero(clear&in_view)),distance,-abs(offset_ratio))
                candidates.append((quality,first))
        if not candidates:
            raise ValueError("No camera intersects the modeled ground")
        quality,eye=max(candidates,key=lambda row:row[0])
        result.append(dict(id=name,eye=(eye/SCALE).tolist(),target=(target/SCALE).tolist(),
                           visible_frontage_probes=quality[1],frontage_probes=len(sampled)))
    return result


def site(name,pilot,output,mesh_kits):
    before=pilot/name
    folder=output/name
    folder.mkdir(parents=True,exist_ok=True)
    manifest=read(before/"candidate-source/manifest.json")
    recipe=read(before/"recipe.json")
    basescene=trimesh.load_scene(before/"candidate-source/campus.glb",process=False)
    placements=recipe["placements"]
    if name==GIANNINI:
        wall,points,registered=measured_portal(recipe,manifest)
        additions,outline,boundaries=portal_meshes(basescene,wall,points,registered)
        masks={wall["id"]:[outline]}
        shops=0
        locations=outline.bounds
        station=(locations[0]+locations[2])/2
        view_height=(locations[1]+locations[3])/2
        width=locations[2]-locations[0]+3
        facade_depth=float(points[:,2].max())
    else:
        wall_ids={"w37061256-0-1","w431330575-0-3"}
        wall=next(w for w in recipe["walls"] if w["id"]=="w37061256-0-1")
        additions,masks,shops=shops_meshes(basescene,recipe,wall_ids)
        boundaries={}
        station=wall["length_m"]*.43
        view_height=wall["grade_m"]-recipe["origin_m"][1]+2.9
        width=wall["length_m"]+5
        facade_depth=.32
    frame=WallFrame.from_edge(*wall["assembly_edge_m"])
    views=matched_views(basescene,frame,station,view_height,width,facade_depth=facade_depth)
    controls=dict(source=source_hash(before/"candidate-source/campus.glb"),recipe=source_hash(before/"recipe.json"),
                  targets=TARGETS[name],walls=sorted(masks),views=views,studio_fov=55)
    write_json(folder/"controls.json",controls)
    upgraded=basescene.copy()
    fitted={}
    for node,mesh,role in additions:
        upgraded.add_geometry(mesh,node_name=node,geom_name=node)
        fitted[node]=role
    placed=replace_modules(placements,recipe["walls"],masks,mesh_kits)
    family={w["feature"]:w["profile"] for w in recipe["walls"] if w["role"]=="front"}
    material_targets={node:("stone" if feature=="w24025042" else wall_role({},family.get(feature,"street_retail")))
                      for feature in TARGETS[name] for node in house_nodes(basescene,feature)}
    finished_kits=refined_kit(mesh_kits)
    collision_proxies={node:(basescene.graph[node][0],basescene.geometry[basescene.graph[node][1]])
                       for node in material_targets}
    modes={"Baseline":(basescene,placements,mesh_kits),"Geometry":(upgraded,placed,mesh_kits),
           "Materials":(tint_shell(basescene,material_targets,{}),placements,finished_kits),
           "Both":(tint_shell(upgraded,material_targets,fitted),placed,finished_kits)}
    checks={}
    for arm,(assembly,items,templates) in modes.items():
        used={item["kit"] for item in items}
        assets={k:templates[k] for k in used}
        dest=folder/arm
        package(assembly,name+" - "+arm,dest,assets,items,views,source_hash(folder/"controls.json"),
                collision_proxies=collision_proxies)
        measured=dest/"Measured scene.glb"
        store_glb(BENCH["extended_scene"](assembly,assets,items),measured)
        reloaded=trimesh.load_scene(measured,process=False)
        checks[arm]=dict(triangle_sha256=digest_geometry(reloaded),
                         facade_modules=len(items),scene_nodes=len(reloaded.graph.nodes_geometry),
                         bytes=measured.stat().st_size)
    for a,b in (("Baseline","Materials"),("Geometry","Both")):
        if checks[a]["triangle_sha256"]!=checks[b]["triangle_sha256"]:
            raise ValueError(f"{name}: material-only change modified world triangles in {a}/{b}")
    write_json(folder/"results.json",dict(name=name,controls=controls,arms=checks,
                                         storefronts=shops,portal_mouths=boundaries,
                                         collision_proxy_hosts=len(collision_proxies),
                                         removed_modules=len(placements)-len(placed)))
    print(name,checks,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pilot",required=True,type=Path)
    parser.add_argument("--site",choices=TARGETS)
    args=parser.parse_args()
    mesh_kits=expand(kits(args.output/"Shared kits"))
    for name in ([args.site] if args.site else TARGETS):
        site(name,args.pilot,args.output,mesh_kits)
