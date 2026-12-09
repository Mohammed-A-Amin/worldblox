"""Build and grade Berkeley's three metric pilot areas and package walkable Studio places."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import Point, STRtree
from PIL import Image
import trimesh

from facades import layout
from cache_tiles import cache_tiles
from sites import SITES
from worldblox import studio_preview as preview
from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.campus_building_grade import feature_nodes, _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import store_glb, uses_flat_normals, write_json
from worldblox.global_survey import prepare_global_survey
from worldblox.grid import Grid, METERS_PER_STUD as SCALE
from worldblox.mapdata import load_map
from worldblox.studio import folder, put
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces
from worldblox.terrain_fit import raster_centers
from worldblox.verify import verify

HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE.parents[1] / "transfer/studio-benchmark/setup.py"))
PAVING = runpy.run_path(str(HERE.parent / "east-bay-landcover/compare.py"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def styles(output, frozen):
    path=output/"reference-scores.json"
    report=json.loads(path.read_text()) if path.is_file() else {"references":[]}
    holdout={fid for site in frozen["sites"].values() for b in site["buildings"]
             if b["split"]=="holdout" for fid in b["ids"]}
    assert all(a["feature"] not in holdout for a in report["references"])
    observations={}
    votes={}
    for asset in report["references"]:
        if asset["feature"]:
            observations[asset["feature"]]=asset["scores"]
        key=asset["predicted"]
        votes[key]=votes.get(key,0)+1
    return dict(buildings=observations,prior={k:v/len(report["references"]) for k,v in votes.items()},
                checkpoint=report.get("checkpoint"),revision=report.get("revision"),
                references=report["references"])


def kits(output):
    meshes=BENCH["kits"](output)
    kit = runpy.run_path(str(HERE.parent/"native-sproul/facade_assets.py"))
    shop = kit["Mesh"]()
    shop.box(0,.05,-.18,8.0,6.6,.23,"recess")
    for j in range(-1,2):
        shop.box(j*2.52,.2,-.36,2.38,4.9,.17,"lightglass" if j==0 else "glass")
    for x in [-3.95,-1.26,1.26,3.95]:
        shop.box(x,.25,-.45,.22,5.4,.36,"bronze")
    shop.box(0,2.96,-.46,8.2,.48,.7,"stone")
    shop.box(0,-2.52,-.48,8.2,.31,.77,"stone")
    shop.box(0,-2.92,-.36,7.9,.5,.33,"wood")
    uv=np.asarray(shop.uv).copy()
    uv[:,1]=1-uv[:,1]
    meshes["Storefront"]=trimesh.Trimesh(vertices=np.asarray(shop.vertices)*SCALE,faces=shop.faces,
        vertex_normals=shop.normals,visual=trimesh.visual.texture.TextureVisuals(
            uv=uv,material=meshes["Sash"].visual.material),process=False)
    return meshes


class PavingSurvey:
    def __init__(self, base, categories, path):
        self.base,self.categories = base,categories
        self.provenance = {**base.provenance, "paving":{"source":"East Bay impervious surfaces 2020",
            "item":"f81d054c0f8e451c8bf66844b87c8f28","sha256":digest(path)}}

    def __getattr__(self,name):
        return getattr(self.base,name)

    def color(self,x,z):
        rgb=self.base.color(x,z).copy()
        # Pull the photographed pavement toward a calibrated regional swatch without deleting its detail.
        for role,color in PAVING["PAVED_COLORS"].items():
            active=shapely.intersects_xy(self.categories[role],x,z)
            rgb[active]=np.rint(.54*rgb[active]+.46*np.asarray(color)).astype("uint8")
        return rgb


def ground_delta(folder,survey,grid):
    predicted,reference=[],[]
    for tile in grid.tiles():
        h=np.load(folder/"terrain"/(tile.key+".npy"))
        xy=raster_centers(tile.bounds,1,(.5,.5))
        truth=survey.reference_ground(*xy.T)
        valid=np.isfinite(truth)
        predicted.extend(TerrainFaces(tile.bounds,h).height(xy[valid]))
        reference.extend(truth[valid])
    values=np.abs(np.asarray(predicted)-np.asarray(reference))
    return dict(samples=len(values),median_m=float(np.median(values)),p90_m=float(np.quantile(values,.9)))


def precise_roof(scene, selected, polygons, compiled, survey, origin):
    grouped=feature_nodes(scene,compiled["features"],None)
    points=[]
    for fid in selected:
        if fid not in polygons or fid not in grouped:
            continue
        poly=polygons[fid]
        xy=raster_centers(poly.bounds,1,(.5,.5))
        old=survey.reference_surface(*xy.T)
        rgb=survey.color(*xy.T)[:,0].astype(float)
        nir=survey.nir(*xy.T).astype(float)
        vegetation=(nir-rgb)/np.maximum(1,nir+rgb)>.28
        valid=(shapely.contains_xy(poly.buffer(-1),*xy.T)&np.isfinite(old)&~vegetation
               &(old>survey.ground(*xy.T)+2.5))
        truth=old[valid]
        roof_names=[n for n in grouped[fid] if n.endswith("_building")]
        if not roof_names or not len(truth):
            continue
        mesh=_world_mesh(scene,roof_names,origin)
        height=mesh_heights(mesh,xy[valid])
        matched=np.isfinite(height)
        points.append(dict(id=fid,eligible=len(truth),matched=int(matched.sum()),
            p90_m=float(np.quantile(np.abs(height[matched]-truth[matched]),.9)) if matched.any() else None))
    return points


def footprints(grid,features,roof_url):
    path=Path(".cache/berkeley-pilot/city-roofs.geojson")
    if not path.is_file():
        return {},None
    data=json.loads(path.read_text())
    polys=[shapely.transform(shapely.geometry.shape(f["geometry"]),grid.project,interleaved=False)
           for f in data["features"] if f["geometry"]]
    index=STRtree(polys)
    matches={}
    for fid,p,_ in features:
        candidates=[(p.intersection(polys[i]).area/p.union(polys[i]).area,i)
                    for i in index.query(p,predicate="intersects")]
        if candidates:
            score,i=max(candidates)
            matches[fid]=dict(roof_edge_iou=round(score,3),
                              centroid_delta_m=round(p.centroid.distance(polys[i].centroid),2))
    return matches,dict(url=roof_url,sha256=digest(path),role="roof outline cross-check only")


def road_clearance(scene,context):
    routes=[f for f in context.features if f.kind=="road" and f.centerline is not None and
            f.tags.get("highway") in ("pedestrian","footway","path","steps")]
    if not routes:
        return dict(total=0,paired=0,buried=0,routes=[])
    ground=[]
    paving=[]
    for node in scene.graph.nodes_geometry:
        mesh_tf, key=scene.graph[node]
        if not node.endswith("_ground") and not any(f"_{mat}_" in node for mat in
                ("asphalt","pavers","brick","concrete","gravel")):
            continue
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(mesh_tf)
        (ground if node.endswith("_ground") else paving).append(mesh)
    c=context.bounds
    xmin,zmin,xmax,zmax=c.bounds
    offset=np.array([(xmin+xmax)/2,(zmin+zmax)/2])
    groups={}
    for route in routes:
        line=route.centerline.intersection(c.buffer(-1))
        pieces=shapely.get_parts(line)
        pts=[np.array(part.interpolate(s).coords[0])-offset for part in pieces
             if part.geom_type=="LineString" and part.length>=3
             for s in np.arange(1,part.length,2.0)]
        if pts:
            groups[route.id,route.tags.get("highway")]=pts
    if not groups:
        return dict(total=0,paired=0,buried=0,routes=[])
    xy=np.concatenate(list(groups.values()))
    ph,gh=(mesh_heights(trimesh.util.concatenate(meshes),xy) if meshes else np.full(len(xy),np.nan)
           for meshes in (paving,ground))
    route_results=[]
    start=0
    for (fid,kind),pts in groups.items():
        total=len(pts)
        pa,gr=ph[start:start+total],gh[start:start+total]
        found=np.isfinite(pa)&np.isfinite(gr)
        buried=int(np.count_nonzero(pa[found]<gr[found]-.02))
        route_results.append(dict(id=fid,kind=kind,samples=total,paired=int(found.sum()),buried=buried))
        start+=total
    return dict(total=len(xy),paired=sum(r["paired"] for r in route_results),
                buried=sum(r["buried"] for r in route_results),routes=route_results)


def scene_cameras(grid, survey, origin, anchors, approved):
    choices=[a for a in anchors if a["feature"] in approved]
    front=max((a for a in choices if a["role"]=="front"),key=lambda a:a["length"],default=None)
    if front is None:
        front=max(anchors,key=lambda a:a["length"])
    side=max((a for a in choices if a["feature"]==front["feature"] and a["role"]=="side"),
             key=lambda a:a["length"],default=None)
    if side is None:
        side=max((a for a in choices if a["role"]=="side"),key=lambda a:a["length"],default=front)

    def to_studs(xz,y):
        return ((np.array([xz[0],y,xz[1]])-origin)/SCALE).tolist()

    def camera(name,a,slope):
        eye,mid=a["eye"],a["mid"]
        return dict(id=name,feature=a["feature"],wall=a["wall"],
                    eye=to_studs(eye,float(survey.ground(*eye))+1.65),
                    target=to_studs(mid,float(survey.ground(*mid))+slope))
    return [camera("Front",front,3.6),camera("Exposed side",side,3.1),camera("Sidewalk",front,.45)]


def put_script(parent,name,source,kind="ModuleScript"):
    obj=folder(parent,kind,name)
    ET.SubElement(obj.find("Properties"),"ProtectedString",name="Source").text=source


def generated_mesh_shading(mesh):
    normals = mesh.vertex_normals
    undefined = np.flatnonzero(np.linalg.norm(normals, axis=1) <= 1e-12)
    if not len(undefined):
        return mesh, normals
    # Opposing triangles in clipped strips can cancel the smooth normal. Use
    # the largest incident triangle's orientation at just those vertices.
    normals = normals.copy()
    remove_collapsed = False
    for vertex in undefined:
        adjacent = mesh.vertex_faces[vertex]
        adjacent = adjacent[adjacent >= 0]
        if len(adjacent):
            face = adjacent[np.argmax(mesh.area_faces[adjacent])]
            if mesh.area_faces[face] > 0:
                a, b, c = mesh.triangles[face]
                normals[vertex] = np.cross(b - a, c - a) / (2 * mesh.area_faces[face])
                continue
        remove_collapsed = True
    if remove_collapsed:
        # Float32 can collapse a narrow clipped strip. Vertices with no
        # incident surface have no normal. Keep every positive-area triangle.
        mesh = mesh.copy()
        mesh.update_faces(mesh.area_faces != 0)
        used = np.unique(mesh.faces)
        mesh.remove_unreferenced_vertices()
        normals = normals[used]
    return mesh, normals


def package(scene, title, folder_path, mesh_kits, modules, views, digest_source, *,
            collision_proxies=None, walkable_nodes=(), spawn_view=None, overview_only=False):
    place=folder_path/(title+".rbxlx")
    root,payload,arrays,images,meta=preview.preview_document(place.stem,SCALE)
    extents=[]
    base=scene.copy()
    for key,mesh in mesh_kits.items():
        base.add_geometry(mesh,node_name="Kit-"+key,geom_name="Kit-"+key)
    proxies=collision_proxies or {}
    for key,(tf,mesh) in proxies.items():
        proxy=trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces,process=False)
        base.add_geometry(proxy,node_name="Collision-"+key,geom_name="Collision-"+key,transform=tf)
    meta["sources"]=[dict(file="regional recipe",sha256=digest_source,variant=title)]
    for node in sorted(base.graph.nodes_geometry):
        tf,key=base.graph[node]
        mesh=base.geometry[key]
        authored={}
        hard_surfaces = node.endswith(("_building-wall-finish", "_building-roof-finish"))
        if not (uses_flat_normals(key) or uses_flat_normals(node) or hard_surfaces or node.startswith("Collision-")):
            mesh, authored["vertex_normals"] = generated_mesh_shading(mesh)
        if mesh.visual.kind=="vertex":
            authored["vertex_colors"]=mesh.visual.vertex_colors
        start=len(meta["meshes"])
        extents.extend(preview.pack_node(tf,mesh,authored,np.zeros(3),SCALE,
                                        arrays,images,meta,node,None,
                                        extent_limit=128 if node.endswith("_ground") else preview.EXTENT_LIMIT))
        for part in meta["meshes"][start:]:
            part["walkable"]=node in walkable_nodes or node.endswith(("_ground","_building")) or any(
                f"_{material}_" in node for material in ("pavers","concrete","brick","asphalt","gravel","wood-deck"))
            if node in proxies:
                part["walkable"]=False
            if node.startswith("Collision-"):
                part["collisionProxy"]=True
                part["walkable"]=True
    preview.write_preview(root,payload,meta,extents,place)
    batch_placements = spawn_view is not None or overview_only
    recipe = dict(kits=list(mesh_kits),modules=[] if batch_placements else modules,views=views)
    put(payload,"LocalFacadePlacements",json.dumps(recipe,separators=(",",":")))
    if batch_placements:
        batches = folder(payload,"Folder","FacadeBatches")
        for start in range(0,len(modules),400):
            put(batches,f"{start:06}",json.dumps(modules[start:start+400],separators=(",",":")))
    after_build = (HERE/"modules.luau").read_text()
    if overview_only:
        # The standard preview camera reads these attributes after assembly in Play mode.
        after_build += '\nlocal v=recipe.views[1]\nroot:SetAttribute("Eye",Vector3.new(table.unpack(v.eye)))\nroot:SetAttribute("Target",Vector3.new(table.unpack(v.target)))'
    else:
        add_player_start(root,(spawn_view or views[0])["eye"])
    put_script(payload,"AfterBuild","return function(root)\n"+BENCH["LIGHTING"]+after_build+"\nend")
    ET.ElementTree(root).write(place,encoding="utf-8",xml_declaration=True)
    preview.write_launcher(place,meta)
    return place


def add_player_start(root,eye):
    camera=next(obj for obj in root.iter("Item") if obj.get("class")=="LocalScript")
    script=camera.find('Properties/ProtectedString[@name="Source"]')
    script.text=f"""local player=game:GetService("Players").LocalPlayer
local wp=game:GetService("ReplicatedStorage").WorldbloxPreview
require(wp.Build).build()
local character=player.Character or player.CharacterAdded:Wait()
local root=character:WaitForChild("HumanoidRootPart")
root.AssemblyLinearVelocity=Vector3.zero
character:PivotTo(CFrame.new({eye[0]}, {eye[1]+4}, {eye[2]}))
"""
    workspace=root.find('Item[@class="Workspace"]')
    spawn=folder(workspace,"SpawnLocation","Pilot start")
    props=spawn.find("Properties")
    ET.SubElement(props,"bool",name="Anchored").text="true"
    ET.SubElement(props,"float",name="Transparency").text="1"
    ET.SubElement(props,"float",name="Duration").text="0"
    size=ET.SubElement(props,"Vector3",name="size")
    cf=ET.SubElement(props,"CoordinateFrame",name="CFrame")
    for key,value in zip("XYZ",(9,.2,9),strict=True):
        ET.SubElement(size,key).text=str(value)
    for key,value in zip("XYZ",(eye[0],eye[1]-7,eye[2]),strict=True):
        ET.SubElement(cf,key).text=str(value)
    for i in range(3):
        for j in range(3):
            ET.SubElement(cf,f"R{i}{j}").text="1" if i==j else "0"


def compile_scene(site_dir,grid,survey,cache,features,scenery,map_source,enhanced, *, roof_guides=None):
    snapshots=[]
    parameters=dict(registered_facades=False,scene_sink=lambda scene:snapshots.append(scene.copy()))
    if enhanced:
        parameters.update(fit_ground_preserve_routes=True,fit_roofs=True)
    if roof_guides:
        parameters.update(roof_guides=roof_guides,select_planar_roofs=True)
    manifest=compile_region(grid,survey,features,copy.deepcopy(scenery),map_source,
                            site_dir,DEFAULT_POLICY,**parameters)
    return snapshots[0],manifest


def site(name, output, cache, frozen, vision, mesh_kits, candidate_label):
    grid=Grid(SITES[name])
    site_dir=output/name
    site_dir.mkdir(parents=True,exist_ok=True)
    features,scenery,map_source=load_map(grid,cache/"osm",building_passages=True)
    assert map_source["responses_sha256"]==frozen["map_hashes"],"Frozen OSM data changed"
    survey=prepare_survey(grid,cache/"worldblox",source="alameda")
    public=prepare_global_survey(grid,cache/"worldblox")
    archive=cache/"east-bay-landcover"/"impervious.zip"
    pathways,path_counts=PAVING["read_paving"](grid,archive)
    regional=PavingSurvey(survey,pathways,archive)
    survey_baseline,prior=compile_scene(site_dir/"baseline-source",grid,public,cache,
                                        features,scenery,map_source,False)
    surface,provenance=compile_scene(site_dir/"candidate-source",grid,regional,cache,
                                      features,scenery,map_source,True)
    old_origin=np.array(prior["assembled_origin_east_up_south_m"])
    origin=np.array(provenance["assembled_origin_east_up_south_m"])
    prior_windows,_=BENCH["facade_layout"](survey_baseline,grid,features,public,old_origin)
    prior_windows=[dict(p,feature=p["wall"].rsplit("-",2)[0])
                   for p in prior_windows if "w24024509" not in p["id"]]

    sections=list(BENCH["shell_sections"](surface,grid,features,include_host_triangles=True))
    kit_bounds={name: mesh.bounds for name,mesh in mesh_kits.items()}
    modules,anchors,walls=layout(sections,features,grid,scenery,survey,origin,vision,kit_bounds)
    tags_modules,_,tag_walls=layout(sections,features,grid,scenery,survey,origin,vision,kit_bounds,tags_only=True)
    selected={x for building in frozen["buildings"] for x in building["ids"]}
    views=scene_cameras(grid,survey,origin,anchors,selected)
    baseline_views=copy.deepcopy(views)
    y_shift=(origin[1]-old_origin[1])/SCALE
    for view in baseline_views:
        view["eye"][1]+=y_shift
        view["target"][1]+=y_shift
    photos = [f for f in vision["references"] if f["feature"] in {i for i,_,_ in features}]
    evidence_hash=digest(site_dir/"candidate-source"/"sources.json")
    recipe=dict(site=name,origin_m=origin.tolist(),metersPerStud=SCALE,placements=modules,views=views,
                walls=walls,tag_only_placements=tags_modules,tag_only_walls=tag_walls,
                vision=vision,sourceHash=evidence_hash)
    write_json(site_dir/"recipe.json",recipe)
    cache_tiles(site_dir,recipe)
    recipe_hash=digest(site_dir/"recipe.json")
    candidate=package(surface,name+" - "+candidate_label,site_dir/"Candidate",mesh_kits,modules,views,recipe_hash)
    baseline=package(survey_baseline,name+" - Baseline",site_dir/"Baseline",mesh_kits,prior_windows,
                     baseline_views,digest(site_dir/"baseline-source"/"sources.json"))
    # Keep a re-openable geometry copy of the authored, attached modules for metric grading.
    trial=BENCH["extended_scene"](surface,mesh_kits,modules)
    store_glb(trial,site_dir/"Measured scene.glb")
    reloaded=trimesh.load_scene(site_dir/"Measured scene.glb",process=False)
    assert set(reloaded.graph.nodes_geometry)==set(trial.graph.nodes_geometry)
    polygons={i:p for i,p,_ in features}
    foot,city=footprints(grid,features,
        "https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/34")
    old_roofs=precise_roof(survey_baseline,selected,polygons,prior,survey,old_origin)
    new_roofs=precise_roof(reloaded,selected,polygons,provenance,survey,origin)
    by_id={}
    for building in frozen["buildings"]:
        for fid in building["ids"]:
            column=[w for w in walls if w["feature"]==fid]
            by_id[fid]=dict(building=building["name"],split=building["split"],walls=column,
                 city_roof_crosscheck=foot.get(fid),tag_only_modules=sum(w["modules"] for w in tag_walls if w["feature"]==fid),
                 candidate_modules=sum(w["modules"] for w in column),
                 reserved_photo_candidates=len(building["photos"]),
                 registered_front=None,registered_side=None,
                 opening_accuracy="unscored, no independently registered facade reference")
    original_route=road_clearance(survey_baseline,scenery)
    new_route=road_clearance(reloaded,scenery)
    record=dict(site=name,metric_frame="east/up/south",candidate=candidate.name,baseline=baseline.name,
            city_crosscheck=city,paving_feature_counts=dict(path_counts),
            ground=dict(baseline=ground_delta(site_dir/"baseline-source",survey,grid),
                        candidate=ground_delta(site_dir/"candidate-source",survey,grid)),
            roofs=dict(baseline=old_roofs,candidate=new_roofs),
            routes=dict(baseline=original_route,candidate=new_route),
            candidate_export_check=verify(site_dir/"candidate-source"),references_for_site=len(photos),
            compared_class_changes=sum(1 for w in walls if w["profile"]!=w["classifier"]["tag_only"]),
            matched_cameras=views,buildings=by_id,
            campus_gate="closed until independent opening accuracy and route regressions are resolved")
    write_json(site_dir/"accuracy.json",record)
    print(name,"ready",len(modules),"facade parts",record["ground"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,default=Path(".cache"))
    p.add_argument("--site",choices=SITES)
    p.add_argument("--candidate-label",default="Accuracy Pilot")
    args=p.parse_args()
    frozen=json.loads((args.output/"evaluation-freeze.json").read_text())
    vision=styles(args.output,frozen)
    mesh_kits=kits(args.output/(args.site or "shared")/"kit")
    for name in ([args.site] if args.site else SITES):
        site(name,args.output,args.cache,frozen["sites"][name],vision,mesh_kits,args.candidate_label)


if __name__=="__main__":
    main()
