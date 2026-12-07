"""Build the map-only and photo-assisted pilot against the existing regional scene."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from shapely import box
import trimesh

from build_pilot import BENCH, PAVING, SCALE, PavingSurvey, compile_scene, digest, kits, package, precise_roof
from cache_tiles import cache_tiles
from campus_geometry import audit as geometry_audit
from campus_kits import expand
from facades import layout
from sites import SITES
from worldblox.export import store_glb, write_json
from worldblox.facade_support import wall_surface
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.verify import verify


def read(path):
    return json.loads(path.read_text())


def roof_view(grid, survey, origin):
    x,z=grid.width*.53,grid.height*.51
    y=float(survey.ground(x,z))
    return dict(id="Roof and eaves",
                eye=((np.array([x+grid.width*.30,y+61,z+grid.height*.34])-origin)/SCALE).tolist(),
                target=((np.array([x,y+10,z])-origin)/SCALE).tolist())


def saved_roof_repro(name, old):
    saved = old.parent / "studio-camera.json"
    if name != "Sproul Plaza" or not saved.exists():
        return None
    c = read(saved)
    return dict(id="Reported roof view",
                eye=[c["cf"][str(i)] for i in (1,2,3)], target=[c["focus"][str(i)] for i in (1,2,3)])


def wall_audit(scene, sections, diagnostics, placements):
    triangles = {(fid,piece,tile.key): verts for fid,piece,_,_,_,tile,verts in sections}
    surfaces = {}
    unsupported = []
    for p in placements:
        row = diagnostics[p["wall"]]
        fid,piece,_ = row["id"].rsplit("-",2)
        start,end = np.array(row["assembly_edge_m"])
        if row["id"] not in surfaces:
            host = triangles[fid,int(piece),row["tile"]]
            axis = (end-start)/np.linalg.norm(end-start)
            surfaces[row["id"]] = wall_surface(host,start,end).buffer(.007), axis
        shell,axis = surfaces[row["id"]]
        transform, key = scene.graph[p["id"]]
        vertices = trimesh.transform_points(scene.geometry[key].vertices, transform)
        station = (vertices[:,[0,2]]-start)@axis
        if not shell.covers(box(station.min(),vertices[:,1].min(),station.max(),vertices[:,1].max())):
            unsupported.append(p["id"])
    return unsupported


def site(name, output, baseline, cache, frozen, library, tiles, mesh_kits):
    grid = Grid(SITES[name])
    folder, old = output/name, baseline/name
    folder.mkdir(exist_ok=True)
    features, scenery, source = load_map(grid,cache/"osm",building_passages=True)
    if source["responses_sha256"] != frozen["map_hashes"]:
        raise ValueError(f"Prior pilot map changed in {name}")
    survey = prepare_survey(grid,cache/"worldblox",source="alameda")
    archive = cache/"east-bay-landcover/impervious.zip"
    paths,_ = PAVING["read_paving"](grid,archive)
    regional = PavingSurvey(survey,paths,archive)
    native = folder/"roof-guides"
    surface, provenance = compile_scene(folder/"candidate-source",grid,regional,cache,features,scenery,
                                        source,True,roof_guides=native)
    old_origin = np.array(read(old/"candidate-source/manifest.json")["assembled_origin_east_up_south_m"])
    origin = np.array(provenance["assembled_origin_east_up_south_m"])
    if not np.array_equal(old_origin,origin):
        raise ValueError("Matched capture requires the original survey origin")
    sections = list(BENCH["shell_sections"](surface,grid,features,include_host_triangles=True))
    bounds = {key: mesh.bounds for key,mesh in mesh_kits.items()}

    views = read(old/"recipe.json")["views"]
    views.append(roof_view(grid,survey,origin))
    reproduce = saved_roof_repro(name,old)
    if reproduce:
        views.append(reproduce)
    visual_enabled = bool(library["evaluation"]["enable_images"])
    recipe = dict(site=name,origin_m=origin.tolist(),metersPerStud=SCALE,views=views,
                  sourceHash=digest(folder/"candidate-source/sources.json"),
                  libraryHash=digest(output/"facade-catalog.json"),
                  roofGuideHash=digest(native/"run.json"),
                  vision=dict(revision=library["revision"], enabled=visual_enabled))

    previous = folder/"Baseline"
    previous.mkdir(exist_ok=True)
    src = next((old/"Candidate").glob("*.rbxlx"))
    if not (previous/src.name).exists():
        shutil.copy2(src,previous/src.name)
    variants = {}
    for arm,tags_only in (("MapOnly",True),("PhotoTrial",False)):
        positions, _, walls = layout(sections,features,grid,scenery,survey,origin,
                                     {},bounds,tags_only=tags_only,catalog_data=tiles)
        variants[arm]=dict(placements=positions,walls=walls)
    chosen = variants["PhotoTrial" if visual_enabled else "MapOnly"]
    recipe.update(chosen)
    recipe["tag_only_placements"]=variants["MapOnly"]["placements"]
    recipe["tag_only_walls"]=variants["MapOnly"]["walls"]
    write_json(folder/"recipe.json",recipe)
    cache_tiles(folder,recipe)

    check = {}
    for arm, row in variants.items():
        used = {p["kit"] for p in row["placements"]}
        assets = {key:value for key,value in mesh_kits.items() if key in used}
        label = "Map Only" if arm == "MapOnly" else "Photo Trial"
        package(surface,name+" - "+label,folder/arm,assets,row["placements"],views,digest(folder/"recipe.json"))
        check[arm] = dict(modules=len(row["placements"]), kits=len(assets),
                          style_counts=dict(Counter(w["profile"] for w in row["walls"])))
    assets = {key:value for key,value in mesh_kits.items() if any(p["kit"]==key for p in chosen["placements"])}
    package(surface,name+" - Berkeley Facade Pilot",folder/"Candidate",assets,chosen["placements"],views,
            digest(folder/"recipe.json"))
    measured = folder/"Measured scene.glb"
    store_glb(BENCH["extended_scene"](surface,assets,chosen["placements"]),measured)
    reloaded = trimesh.load_scene(measured,process=False)
    unsupported = wall_audit(reloaded,sections,{w["id"]:w for w in chosen["walls"]},chosen["placements"])
    if unsupported:
        raise ValueError(f"{name}: unsupported facade modules {unsupported[:8]}")
    polygons = {fid:poly for fid,poly,_ in features}
    selected = {f for b in frozen["buildings"] if b["split"]=="holdout" for f in b["ids"]}
    old_world = trimesh.load_scene(old/"candidate-source/campus.glb",process=False)
    old_manifest = read(old/"candidate-source/manifest.json")
    old_roofs = precise_roof(old_world,selected,polygons,old_manifest,survey,origin)
    new_roofs = precise_roof(reloaded,selected,polygons,provenance,survey,origin)
    geometry = geometry_audit(old_world,reloaded,old_manifest,provenance,survey,origin,
                              {f:p.intersection(grid.polygon) for f,p in polygons.items()},selected)
    record = dict(site=name,matched_cameras=views,unsupported_modules=unsupported,variants=check,
                  candidate_export_check=verify(folder/"candidate-source"),
                  geometry=geometry,
                  prior_roofs=old_roofs, candidate_roofs=new_roofs,
                  roof_decisions=[dict(id=r["id"], name=r["name"],
                                       decisions=[dict(fit=p.get("roof_fit"),plane=p.get("planar_shell_selection"))
                                                  for p in r["pieces"]])
                                  for r in provenance["features"] if r["id"] in polygons],
                  selected="PhotoTrial" if visual_enabled else "MapOnly")
    write_json(folder/"accuracy.json",record)
    print(name,check,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--baseline",required=True,type=Path)
    parser.add_argument("--cache",default=Path(".cache"),type=Path)
    parser.add_argument("--site",choices=SITES)
    args=parser.parse_args()
    book=read(args.output/"facade-catalog.json")
    study=read(args.output/"style-evaluation.json")
    by_family=defaultdict(list)
    for row in book["layouts"]:
        by_family[row["family"]].append(row)
    dataset=read(args.output/"campus-freeze.json")
    identities={fid:r["id"] for r in dataset["population"] for fid in r["ids"]}
    info=dict(by_family=by_family,identities=identities,image_scores=study["deployment_scores"])
    frozen=read(args.output/"evaluation-freeze.json")
    assets=expand(kits(args.output/"Shared assets"))
    for name in ([args.site] if args.site else SITES):
        site(name,args.output,args.baseline,args.cache,frozen["sites"][name],study,info,assets)
