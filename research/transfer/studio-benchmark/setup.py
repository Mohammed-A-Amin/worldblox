"""Freeze two map-based scenes and package three Studio treatments per site."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import Point
import trimesh

from worldblox import studio_preview as preview
from worldblox.build import compile_region, place_features
from worldblox.buildings import DEFAULT_POLICY
from worldblox.export import store_glb, uses_flat_normals, write_json
from worldblox.global_survey import PALETTE, prepare_global_survey
from worldblox.grid import Grid, METERS_PER_STUD as SCALE
from worldblox.mapdata import load_map
from worldblox.studio import folder, put
from worldblox.terrain import TerrainFaces

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1] / "berkeley/native-sproul/facade_assets.py"
SITES = {
    "Berkeley": (-122.26010, 37.86978, -122.25860, 37.87099),
    "Rotterdam": (4.481, 51.9175, 4.4841, 51.9186),
}
RUBRIC = {
    "dimensions": ["facade relief and trim", "material definition", "silhouette cleanliness",
                   "paving or terrain transitions"],
    "anchors": ["1 absent or obscured", "2 weak with major artifacts",
                "3 readable with visible artifacts", "4 clear with minor artifacts",
                "5 crisp and coherent"],
    "scoring": "Score visible criteria only. Leave other criteria blank. Allow ties.",
}
LIGHTING = """local light=game:GetService("Lighting")
light.ClockTime=14.25
light.Brightness=2.1
light.GlobalShadows=true
light.Ambient=Color3.fromRGB(104,108,113)
light.OutdoorAmbient=Color3.fromRGB(145,145,144)
if not game:GetService("RunService"):IsRunning() then workspace.Terrain.Decoration=false end
"""
# Voxel colors come from the same class palette as the exported ground pixels.
MATERIALS = {
    0: "Ground", 10: "LeafyGrass", 20: "Mud", 30: "Grass", 40: "Salt",
    50: "Pavement", 60: "Rock", 70: "Snow", 80: "Water", 90: "Marsh",
    95: "Slate", 100: "Sandstone",
}


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def kits(out):
    kit_code = runpy.run_path(str(KIT))
    out.mkdir(parents=True, exist_ok=True)
    kit_code["make_images"](out)
    atlas = Image.open(out / "joinery.png").copy()
    material = trimesh.visual.material.PBRMaterial(
        name="Procedural joinery", baseColorTexture=atlas, roughnessFactor=.78, metallicFactor=0
    )
    templates = {"Sash": kit_code["window"](False), "Fanlight": kit_code["window"](True),
                 "Entry": kit_code["doorway"](), "Cornice": kit_code["cornice"]()}
    meshes = {}
    for name, template in templates.items():
        uv = np.asarray(template.uv).copy()
        uv[:, 1] = 1 - uv[:, 1]
        meshes[name] = trimesh.Trimesh(
            vertices=np.asarray(template.vertices) * SCALE, faces=template.faces,
            vertex_normals=template.normals, process=False,
            visual=trimesh.visual.texture.TextureVisuals(uv=uv, material=material))
    return meshes


def shell_sections(base, grid, features, *, include_host_triangles=False):
    # Only parent shells produced by the default generator are used as facade hosts.
    parts = place_features(features, grid)
    for tile in grid.tiles():
        for ident, polygons, tags, _ in parts[tile.row, tile.col]:
            for k, poly in enumerate(polygons):
                prefix = f"{tile.key}_{ident.replace(':', '_')}_{k}_"
                hosts = [node for node in base.graph.nodes_geometry
                         if node.startswith(prefix) and node.endswith("_building")]
                if not hosts or poly.area < 30:
                    continue
                tops = []
                triangles = []
                for name in hosts:
                    transform, key = base.graph[name]
                    mesh = base.geometry[key]
                    vertices = trimesh.transform_points(mesh.vertices, transform)
                    tops.append(vertices[:, 1].max())
                    if include_host_triangles:
                        triangles.append(vertices[mesh.faces])
                poly = shapely.orient_polygons(poly.simplify(.08))
                section = (ident, k, poly, tags, float(max(tops)), tile)
                yield (*section, np.concatenate(triangles)) if include_host_triangles else section


def facade_layout(base, grid, features, survey, origin):
    placements, anchors = [], []
    footprint = shapely.union_all([poly.intersection(grid.polygon) for _, poly, _ in features])
    for ident, piece, poly, tags, top, tile in shell_sections(base, grid, features):
        style = "Fanlight" if tags.get("building") in {"civic","university","school","church"} else "Sash"
        seed = int(hashlib.sha256(ident.encode()).hexdigest()[:8],16)
        pitch = 3.2 + (seed % 11) * .035
        coords = np.asarray(poly.exterior.coords)
        edges = list(zip(coords[:-1], coords[1:]))
        lengths = [np.linalg.norm(b-a) for a,b in edges]
        eligible = [i for i,(a,b) in enumerate(edges) if lengths[i] >= 4.6
                    and grid.polygon.boundary.distance(Point(*(a+b)/2)) > .15]
        if not eligible:
            continue
        primary = max(eligible, key=lambda i:lengths[i])
        for i in eligible:
            a,b = edges[i]
            along = (b-a) / lengths[i]
            outward = np.array([along[1], -along[0]])
            center = (a+b)/2
            grade = float(survey.ground(*center)) - origin[1]
            height = top-grade
            if height < 3.5:
                continue
            levels = min(3, max(1,int(height/3.4)))
            bays = min(12,max(1,int(lengths[i]/pitch)))
            width = lengths[i]/bays
            wall = f"{ident}-{piece}-{i}"
            for j in range(bays):
                xy = a + along * (j+.5) * width + outward * .11
                for level in range(levels):
                    is_entry = level == 0 and i == primary and j == bays//2
                    at_y = float(survey.ground(*xy))-origin[1]+1.12 if is_entry else grade+1.75+3.3*level
                    mesh = "Entry" if is_entry else style
                    if at_y+1.6 < top:
                        placements.append(dict(id=f"facade-{wall}-{j}-{level}", kit=mesh, wall=wall,
                                               xyz=[xy[0]-origin[0],at_y,xy[1]-origin[2]], along=along.tolist()))
                xy = a + along * (j+.5) * width + outward * .14
                placements.append(dict(id=f"cornice-{wall}-{j}", kit="Cornice", wall=wall,
                                       xyz=[xy[0]-origin[0],top-.48,xy[1]-origin[2]], along=along.tolist(),
                                       widthScale=width/(4*SCALE)))
            for offset in (11,8,5,3):
                eye = center + outward*offset
                if grid.polygon.buffer(-1).covers(Point(*eye)) and not footprint.buffer(.6).covers(Point(*eye)):
                    anchors.append(dict(feature=ident, wall=wall, mid=center.tolist(), eye=eye.tolist(),
                                        along=along.tolist(), length=float(lengths[i])))
                    break
    return placements, anchors


def edge_samples(scenery, grid):
    roads = [f for f in scenery.features if f.kind=="road" and f.material in
             {"concrete","pavers","brick","asphalt","gravel"} and f.geometry.intersects(grid.polygon)]
    if not roads:
        raise ValueError("Benchmark crop needs a mapped hard-surface path")
    paved = shapely.union_all([f.geometry.intersection(grid.polygon) for f in roads])
    candidates = []
    for f in sorted(roads,key=lambda f:f.id):
        for p in shapely.get_parts(f.geometry.intersection(grid.polygon)):
            if p.geom_type != "Polygon" or p.area < 9:
                continue
            line = p.exterior
            for fraction in (.17,.37,.57,.77):
                t = fraction*line.length
                q = np.array(line.interpolate(t).coords[0])
                along = np.array(line.interpolate(t+.24).coords[0])-np.array(line.interpolate(t-.24).coords[0])
                normal = np.array([along[1],-along[0]]) / np.linalg.norm(along)
                coords = q + np.linspace(-1.5,1.5,13)[:,None]*normal
                inside = [paved.covers(Point(*xy)) for xy in coords]
                if sum(a!=b for a,b in zip(inside,inside[1:]))==1 and grid.polygon.buffer(-3).covers(Point(*q)):
                    candidates.append(dict(feature=f.id, edge=q.tolist(), normal=normal.tolist(),
                                           coords=coords.tolist(), inside=inside))
    if not candidates:
        raise ValueError("No well-defined mapped edge probes")
    return candidates


def cameras_for(grid, survey, origin, anchors, paving):
    def location(xz, y):
        return ((np.array([xz[0],y,xz[1]])-origin)/SCALE).tolist()

    def view(name, feature, eye, target, ey, ty, wall=None):
        return dict(id=name, feature=feature, wall=wall,
                    eye=location(eye,ey), target=location(target,ty))
    # Prefer a building with a true return and an unobstructed source-footprint approach.
    first = max(anchors, key=lambda a:a["length"])
    other = [a for a in anchors if a["feature"]==first["feature"]
             and abs(np.dot(a["along"],first["along"])) < .55]
    if not other:
        other = [a for a in anchors if abs(np.dot(a["along"],first["along"])) < .55]
    second = max(other,key=lambda a:a["length"])
    views = []
    for name,a in zip(("Facade front","Facade return"),(first,second),strict=True):
        eye,mid = a["eye"],a["mid"]
        views.append(view(name,a["feature"],eye,mid,float(survey.ground(*eye))+1.65,
                          float(survey.ground(*mid))+3,a["wall"]))
    for name, probe in zip(("Paving near","Paving far"),(paving[0],paving[-1]),strict=True):
        edge,normal=np.asarray(probe["edge"]),np.asarray(probe["normal"])
        eye = np.clip(edge+normal*4+np.array([-normal[1],normal[0]])*3,1,[grid.width-1,grid.height-1])
        views.append(view(name,probe["feature"],eye,edge,float(survey.ground(*eye))+1.65,float(survey.ground(*edge))))
    eye = [grid.width*.37, grid.height*.68]
    look = [grid.width*.56,grid.height*.43]
    views.append(view("Streetscape","Block",eye,look,float(survey.ground(*eye))+1.65,float(survey.ground(*look))+1))
    views.append(view("Overview","Block",[grid.width*1.21,grid.height*1.06],look,
                      float(survey.ground(*look))+max(grid.width,grid.height)*.87,float(survey.ground(*look))))
    return views


def terrain_samples(tiles, heights, grid, survey, origin):
    min_x = math.floor(-origin[0]/SCALE/4)*4
    min_z = math.floor(-origin[2]/SCALE/4)*4
    max_x = math.ceil((grid.width-origin[0])/SCALE/4)*4
    max_z = math.ceil((grid.height-origin[2])/SCALE/4)*4
    x,z = np.meshgrid(np.arange(min_x+2,max_x,4),np.arange(min_z+2,max_z,4),indexing="ij")
    xy = np.stack((x*SCALE+origin[0], z*SCALE+origin[2]),axis=-1)
    xy = np.clip(xy,0,[grid.width,grid.height])
    elevations = np.zeros(x.shape)
    for tile in tiles:
        west,north,east,south=tile.bounds
        mask = (xy[...,0]>=west)&(xy[...,0]<=east)&(xy[...,1]>=north)&(xy[...,1]<=south)
        elevations[mask] = TerrainFaces(tile.bounds,heights[tile.key]).height(xy[mask])
    elevations=(elevations-origin[1])/SCALE
    land = survey.landcover(xy[...,0],xy[...,1])
    return dict(x=min_x,z=min_z, bottom=math.floor(elevations.min()/4)*4-8,
                top=math.ceil(elevations.max()/4)*4+4,
                heights=np.rint(elevations*100).astype(int).tolist(),
                cover=land.tolist(), materials={k:[v,list(PALETTE[k])] for k,v in MATERIALS.items()})


def instance_transform(placement):
    dx,dz = placement["along"]
    transform = np.eye(4)
    width = placement.get("widthScale", 1)
    height = placement.get("heightScale", 1)
    depth = placement.get("depthScale", 1)
    transform[:3,:3] = [[dx*width,0,-dz*depth],[0,height,0],[dz*width,0,dx*depth]]
    transform[:3,3] = placement["xyz"]
    return transform


def extended_scene(base, meshes, placements):
    scene=base.copy()
    for p in placements:
        key="Kit-"+p["kit"]
        scene.geometry[key]=meshes[p["kit"]]
        scene.graph.update(frame_to=p["id"],matrix=instance_transform(p), geometry=key)
    return scene


def after_build(place, path, plan, extras=None):
    xml=ET.parse(place)
    payload=next(i for i in xml.iter("Item") if i.findtext("Properties/string")=="WorldbloxPreview")
    put(payload,"BenchmarkPlan",json.dumps(plan,separators=(",",":")))
    if extras is not None:
        put(payload,"BenchmarkNative",json.dumps(extras,separators=(",",":")))
    script=folder(payload,"ModuleScript","AfterBuild")
    script_body = LIGHTING
    if extras is not None:
        script_body += (HERE/"terrain.luau").read_text()
    ET.SubElement(script.find("Properties"),"ProtectedString",name="Source").text = (
        "return function(root)\n"+script_body+"\nend")
    xml.write(path,encoding="utf-8",xml_declaration=True)


def pack_direct(scene, place, recipe, *, native=False, meshes=None):
    xml,data,arrays,images,meta=preview.preview_document(place.stem,SCALE)
    meta["sources"]=[dict(file="scene-recipe.json",sha256=recipe["digest"],arm="native" if native else "control")]
    if native:
        for key,mesh in meshes.items():
            scene.add_geometry(mesh,node_name="Kit-"+key,geom_name="Kit-"+key)
    extents=[]
    for node in sorted(scene.graph.nodes_geometry):
        transform,key=scene.graph[node]
        if native and node.endswith("_ground"):
            continue
        mesh=scene.geometry[key]
        attrs={}
        if not uses_flat_normals(key):
            attrs["vertex_normals"] = mesh.vertex_normals
        if mesh.visual.kind == "vertex":
            attrs["vertex_colors"] = mesh.visual.vertex_colors
        # glTF accessors store coordinates as float32. Quantize direct input at the same boundary.
        quantized=mesh.copy()
        quantized.vertices=np.asarray(mesh.vertices,dtype="float32")
        extents.extend(preview.pack_node(transform,quantized,attrs,np.zeros(3),SCALE,
                                         arrays,images,meta,node,None))
    preview.write_preview(xml,data,meta,extents,place)
    return meta


def probes_for(tiles, heights, survey, origin, paving):
    probes=[]
    for group, p in enumerate([paving[0],paving[-1]],start=1):
        for xy, inside in zip(p["coords"], p["inside"], strict=True):
            probe=([(xy[0]-origin[0])/SCALE,(xy[1]-origin[2])/SCALE])
            probes.append(dict(xz=probe,paving=inside, group=group,
                               height=(float(survey.ground(*xy))-origin[1])/SCALE))
    for a,b in zip(tiles,tiles[1:]):
        if a.row!=b.row or a.col+1!=b.col:
            continue
        bound=a.bounds[2]
        for z in np.linspace(a.bounds[1]+1,a.bounds[3]-1,29):
            # Paired true heights from the source's continuous terrain surface.
            points=np.array([[bound-.14,z],[bound+.14,z]])
            expected=[TerrainFaces(t.bounds,heights[t.key]).height(p[None,:])[0]
                      for t,p in zip((a,b),points,strict=True)]
            for point, value in zip(points,expected,strict=True):
                probes.append(dict(xz=((point-origin[[0,2]])/SCALE).tolist(),
                                   height=float((value-origin[1])/SCALE),group=3))
    return probes


def pavement_heights(scene, probes):
    meshes=[]
    for node in scene.graph.nodes_geometry:
        if not any(f"_{material}_" in node for material in ("concrete","pavers","asphalt","brick","gravel")):
            continue
        transform,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    combined=trimesh.util.concatenate(meshes)
    indexes=[i for i,p in enumerate(probes) if p["group"] in (1,2)]
    starts=np.array([[probes[i]["xz"][0]*SCALE,200,probes[i]["xz"][1]*SCALE] for i in indexes])
    hits,rays,_=combined.ray.intersects_location(starts,np.tile([0,-1,0],(len(starts),1)))
    for ray, hit in zip(rays,hits,strict=True):
        p=probes[indexes[ray]]
        p["paveHeight"]=max(p.get("paveHeight",-1e9),float(hit[1]/SCALE))


def studio_fixture(site, directory, cache, kit):
    grid=Grid(SITES[site])
    survey=prepare_global_survey(grid,cache/"worldblox")
    features,scenery,map_source=load_map(grid,cache/"osm",building_passages=True)
    base=[]
    raw=directory/"source"
    compiled=compile_region(grid,survey,features,scenery,map_source,raw,DEFAULT_POLICY,
                            registered_facades=False,scene_sink=lambda scene:base.append(scene.copy()))
    base=base[0]
    origin=np.asarray(compiled["assembled_origin_east_up_south_m"])
    heights={t.key:np.load(raw/"terrain"/(t.key+".npy")) for t in grid.tiles()}
    tiles=list(grid.tiles())
    placements,anchors=facade_layout(base,grid,features,survey,origin)
    paving=edge_samples(scenery,grid)
    views=cameras_for(grid,survey,origin,anchors,paving)
    grid_data=terrain_samples(tiles,heights,grid,survey,origin)
    probes=probes_for(tiles,heights,survey,origin,paving)
    pavement_heights(base,probes)
    recipe=dict(site=site,bounds=grid.bounds,origin=origin.tolist(),metersPerStud=SCALE,
                map=map_source,survey=survey.provenance,policy=compiled["policy"],
                heightHashes={p.name:sha(p) for p in (raw/"terrain").glob("*.npy")},
                atlasHash=sha(directory.parent/"kit"/"joinery.png"),poses=views,probes=probes,
                rubric=RUBRIC,settings={"fieldOfView":55,"decoration":False,"lighting":LIGHTING},
                placements=placements,terrain=grid_data)
    recipe["digest"]=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    write_json(directory/"scene-recipe.json",recipe)
    scene=extended_scene(base,kit,placements)
    glb=directory/"Benchmark.glb"
    store_glb(scene,glb)
    # Quantify the shared asset detail and record pre-render camera-facing module targets.
    signoff=dict(recipeHash=recipe["digest"],poses=views,probes=probes,site=site,
                 moduleCount=len(placements),moduleTriangles=sum(len(kit[p["kit"]].faces) for p in placements),
                 wallModules={v["id"]:[p["id"] for p in placements if p["wall"]==v["wall"]]
                              for v in views if v["wall"]})
    for arm in ("GLB","Native","Control"):
        name=f"{site} - {arm}.rbxlx"
        place=directory/arm/name
        if arm=="GLB":
            metadata=preview.pack(glb,place)
        elif arm=="Control":
            metadata=pack_direct(scene,place,recipe)
        else:
            metadata=pack_direct(base,place,recipe,native=True,meshes=kit)
        after_build(place,place,signoff,dict(terrain=grid_data,placements=placements) if arm=="Native" else None)
        preview.write_launcher(place,metadata)
    # Single Studio document permits identical camera and viewport when swapping arms.
    combined=ET.Element("roblox",version="4")
    folder(combined,"Workspace","Workspace")
    storage=folder(combined,"ReplicatedStorage","ReplicatedStorage")
    for arm in ("GLB","Native","Control"):
        xml=ET.parse(directory/arm/f"{site} - {arm}.rbxlx")
        subtree=xml.find('.//Item[@class="ReplicatedStorage"]/Item')
        subtree.find('Properties/string').text=arm
        storage.append(subtree)
    ET.ElementTree(combined).write(directory/f"{site} - Benchmark Capture.rbxlx",
                                   encoding="utf-8",xml_declaration=True)
    print(f"{site}: {len(placements)} window, doorway and trim modules; frozen {recipe['digest'][:12]}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    args=parser.parse_args()
    kit=kits(args.output/"kit")
    for site in SITES:
        studio_fixture(site,args.output/site,args.cache,kit)


if __name__=="__main__":
    main()
