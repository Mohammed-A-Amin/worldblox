"""Build the Berkeley exterior or transfer its procedural geometry to a city profile."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
from shapely import Point, box
import trimesh

from assemble_campus_pilot import wall_audit
from build_pilot import BENCH, PAVING, SCALE, digest, kits, package, road_clearance
from campus_catalog import FAMILIES, procedural_catalog
from campus_kits import expand
from city_profile import AUXILIARY, load_city_profile
from jev_building_use import JevBuildingUse
from facade_detail import DETAIL_PREFIX, plan_recesses, recessed_kits
from facades import layout, plan_building_families
from realism_study import house_nodes, read, replace_modules, shops_meshes, tint_shell
from sites import SITES
from streetscape import StreetscapeGround, tagged_sidewalks
import json
from worldblox.architectural_materials import authored_roof_role, authored_wall_role, refined_kit, wall_role
from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.export import mesh_snapshot, store_glb, write_json
from worldblox.grid import Grid
from worldblox.landmarks import add_shop_signs, plan_by_height, restyle as restyle_landmarks
from worldblox.mapdata import load_map
from worldblox.photo_walls import mount as mount_photos
from worldblox.road_details import dress_roads
from worldblox.survey import prepare_survey
from worldblox.verify import verify, verify_live_scene


class MappedGround:
    """Render land use and pavement polygons with procedural ground colors."""

    def __init__(self, survey, scenery, paving, archive):
        self.survey = survey
        swatches = {"grass": (113, 136, 90), "water": (67, 112, 125), "gravel": (154, 142, 123),
                    "asphalt": (105, 102, 99), "concrete": (163, 155, 141), "pavers": (159, 143, 127),
                    "brick": (151, 121, 100)}
        self.layers = [(shape, PAVING["PAVED_COLORS"][kind]) for kind, shape in paving.items()]
        for kind,color in swatches.items():
            geometry = shapely.union_all([f.geometry for f in scenery.features
                                          if f.kind in {"area", "grove"} and f.material == kind])
            if not geometry.is_empty:
                self.layers.append((geometry,color))
        self.provenance = {**survey.provenance,
            "imagery_policy": "No photographs loaded. Ground colors use mapped polygons and procedural swatches.",
            "paving": {"source": "East Bay impervious surfaces vector polygons", "sha256": digest(archive)}}

    def __getattr__(self, name):
        return getattr(self.survey,name)

    def terrain_color(self, x, z):
        rgb = np.tile([124.,135.,101.], (len(x),1))
        for shape,color in self.layers:
            rgb[shapely.intersects_xy(shape,x,z)] = color
        grain = 1.8*np.sin(8.31*x+5.72*z) + 2.3*np.cos(.17*x-.25*z)
        return np.rint(rgb+grain[:,None]).clip(0,255).astype(np.uint8)


def cameras(grid, survey, origin, anchors, walls, *, areas=None):
    """Choose area views from the current mapped wall anchors and terrain."""
    result = {}

    def pose(ident, eye, target):
        return {"id": ident, "eye": ((np.array(eye)-origin)/SCALE).tolist(),
                "target": ((np.array(target)-origin)/SCALE).tolist()}

    for name,bounds in (SITES if areas is None else areas).items():
        west,south,east,north = bounds
        x0,z0 = grid.project(west,north)
        x1,z1 = grid.project(east,south)
        area = box(x0,z0,x1,z1)
        center = np.array([area.centroid.x,area.centroid.y])
        x,z = center
        y = float(survey.ground(x,z))
        overhead = pose("Roof and eaves", [x+96,y+86,z+109], [x,y+8,z])
        eligible = [a for a in anchors if a["role"] == "front" and area.covers(Point(a["mid"]))]
        if not eligible:
            result[name] = [overhead]
            continue
        # Prefer substantial frontages near the district's center. The scene and camera list
        # derive from the same map snapshot, with no saved photographic camera registrations.
        candidate = min(eligible,key=lambda a: (np.linalg.norm(np.array(a["mid"])-center)
                        - min(a["length"],36)*1.5, a["wall"]))
        tx,tz = candidate["mid"]
        ex,ez = candidate["eye"]
        eye_y = float(survey.ground(ex,ez)) + 1.65
        wall_y = walls[candidate["wall"]]["grade_m"]
        result[name] = [pose("Across sidewalk", [ex,eye_y,ez], [tx,wall_y+3.0,tz]),overhead]

    if areas is not None:
        x, z = grid.width / 2, grid.height / 2
        y = float(survey.ground(x,z))
        extent = max(grid.width, grid.height)
        result["Overview"] = [pose("Overview", [x-extent*.60,y+extent*.76,z+extent*.67], [x,y,z])]
        return result
    x,z = grid.width*.47,grid.height*.43
    y = float(survey.ground(x,z))
    result["Campus"] = [pose("Overview", [x-810,y+1080,z+885], [x-115,y+8,z+75])]
    return result


def area_tiles(grid, bounds):
    west,south,east,north = bounds
    x0,z0 = grid.project(west,north)
    x1,z1 = grid.project(east,south)
    area = box(x0,z0,x1,z1)
    return {tile.key for tile in grid.tiles() if tile.polygon.intersection(area).area > 0}


def package_areas(root, grid, scene, proxies, modules, assets, walls, views, source_hash, title, *, walkable=()):
    additions = defaultdict(set)
    for node in scene.graph.nodes_geometry:
        if not node.startswith(("fitted-shop-", "fitted-trim-")):
            continue
        wall = node.split("-",2)[2].rsplit("-",2)[0] if node.startswith("fitted-shop-") else node.split("-",2)[2].rsplit("-",1)[0]
        additions[walls[wall]["tile"]].add(node)
    places = []
    for name,bounds in SITES.items():
        tiles = area_tiles(grid,bounds)
        extras = set().union(*(additions[key] for key in tiles))
        region = trimesh.Scene()
        for node in scene.graph.nodes_geometry:
            if node[:7] in tiles or node in extras:
                matrix,key = scene.graph[node]
                region.add_geometry(scene.geometry[key],node_name=node,geom_name=node,transform=matrix)
        items = [module for module in modules if module["tile"] in tiles]
        used = {m["kit"] for m in items}
        places.append(package(region,title+" - "+name,root/"Roblox Studio"/name,
                {k:assets[k] for k in used},items,views[name],source_hash,
                walkable_nodes=walkable,
                collision_proxies={k:v for k,v in proxies.items() if k[:7] in tiles}))
    return places


def build(root, cache, skip_studio, *, art_directed=False, roofer=None, roof_guides=None, reported_camera=None,
          reuse_geometry=False, campus_studio=False, facade_detail=False, campus_refinement=False, city=None,
          streetscape=False, export_glb=False, generation_only=False, wall_observations=None, campus_detail_replay=None, area_refinements=None,
          ground_photo_facades=False, road_details=False, photo_walls=None, landmarks=None, auto_styles=None):
    if ground_photo_facades and (campus_detail_replay is None or wall_observations is None):
        raise ValueError("Ground-photo facades need the Berkeley detail replay and surveyed wall source")
    if area_refinements is not None and (campus_detail_replay is None or wall_observations is None):
        raise ValueError("Area refinements need the Berkeley detail replay and surveyed wall source")
    if campus_detail_replay is not None and not (
        city is None and campus_studio and campus_refinement and facade_detail and streetscape
        and not (skip_studio or reuse_geometry or export_glb)
    ):
        raise ValueError("The Berkeley detail replay requires the full native campus streetscape")
    use_glb = export_glb or skip_studio or reuse_geometry
    if wall_observations is not None and (city is not None or reuse_geometry):
        raise ValueError("Wall observations require a fresh Berkeley survey compile")
    if city is not None:
        if roofer or roof_guides:
            raise ValueError("City profiles use the global survey adapter")
        art_directed = facade_detail = campus_refinement = True
    grid = Grid() if city is None else city.grid
    features,scenery,map_source = load_map(grid,cache/"osm",building_passages=True)
    if art_directed and city is None:
        dated = read(Path(__file__).with_name("dated_campus_evidence.json"))
        features = [(ident,poly,{**dated.get(ident,{}).get("tags",{}),**tags}) for ident,poly,tags in features]
        map_source = {**map_source,"dated_building_records":dated}
    if city is None:
        data = prepare_survey(grid,cache/"worldblox",source="alameda",imagery=False)
        archive = cache/"east-bay-landcover/impervious.zip"
        paving,_ = PAVING["read_paving"](grid,archive)
        survey = MappedGround(data,scenery,paving,archive)
    else:
        survey = prepare_survey(grid,cache/"worldblox",source="global",imagery=False)
        map_source = {**map_source, "city_profile": {"title": city.title, "version": city.version,
                      "sha256": city.sha256, "sources": list(city.sources)}}
    scenery.low_relief_paving = True
    sidewalk_report = None
    if streetscape:
        scenery, sidewalk_report = tagged_sidewalks(scenery, features)
        survey = StreetscapeGround(survey, scenery)
    road_report = None
    if road_details:
        scenery, road_report = dress_roads(scenery, features)
        print(f"Road details: {road_report}", flush=True)
    crossings = canopy = None
    if campus_detail_replay is not None:
        from surveyed_crossings import prepare_crossings
        from worldblox.canopy import infer_survey_canopy

        # Use NIR to locate vegetation without changing the roof or terrain imagery inputs.
        vegetation = prepare_survey(grid, cache/"worldblox", source="alameda", imagery=True)
        enhanced, canopy = infer_survey_canopy(grid, vegetation, features, scenery, over_paths=True)
        map_source["regional_vegetation"] = {
            "mode": "survey-supported crowns and pedestrian clearance",
            "primary": vegetation.provenance["primary_lidar"],
            "naip": vegetation.provenance["naip"],
            "mapped_scenery_counts": dict(Counter(item.kind for item in scenery.features)),
            "inferred_crowns": len(canopy["accepted"]),
        }
        scenery = replace(scenery, features=enhanced.features, index=enhanced.index)
        del vegetation
        scenery, crossings = prepare_crossings(scenery, campus_detail_replay)
        map_source["survey_bridge_trial"] = crossings["decks"]
    layouts = procedural_catalog(FAMILIES)
    by_family = defaultdict(list)
    for item in layouts:
        by_family[item["family"]].append(item)
    authored = {"by_family":by_family,"identities":map_source["building_parent_ids"]}
    planned = None
    if art_directed:
        if city is None:
            x0,z0 = grid.project(-122.2624,37.8746)
            x1,z1 = grid.project(-122.2501,37.8699)
            authored["campus_precinct"] = box(x0,z0,x1,z1)
        else:
            authored["city"] = city
        planned = plan_building_families(features,scenery,survey,authored)
    dest = root/"Rebuilt"
    if dest.exists() and not reuse_geometry:
        raise FileExistsError(f"Choose a fresh output directory: {dest} already exists")
    source_path = dest/"geometry"
    guides = roof_guides
    if roofer:
        from map_lidar_roofs import prepare_roof_guides
        guides = guides or root/"dense-roof-guides"
        if not (guides/"run.json").is_file():
            prepare_roof_guides(guides,grid,survey,features,map_source,cache,roofer,
                                model_format="glb" if use_glb else "npz")
    stages = []
    if reuse_geometry:
        manifest = read(source_path/"manifest.json")
        if read(source_path/"sources.json")["map"] != map_source:
            raise ValueError("The staged geometry uses a different map snapshot")
        staged_streetscape = "streetscape_finish" in read(source_path/"sources.json")["survey"]
        if streetscape != staged_streetscape:
            raise ValueError("The staged geometry uses a different streetscape setting")
    else:
        manifest = compile_region(grid,survey,features,scenery,map_source,source_path,DEFAULT_POLICY,
                                  registered_facades=False,fit_ground_preserve_routes=city is None,
                                  regularize_roofs=city is None,
                                  roof_guides=guides,select_planar_roofs=guides is not None,preview_roofs=art_directed,
                                  roof_families={k:v["family"] for k,v in planned.items()} if planned else None,
                                  wall_observations=wall_observations,
                                  streetscape_roofs=streetscape,write_glb=use_glb,
                                  scene_sink=None if use_glb else stages.append)
    store = read(source_path/"sources.json")
    assert "naip" not in store["survey"]
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    if use_glb:
        scene = trimesh.load_scene(source_path/"campus.glb",process=False)
        tile_checks = verify(source_path)
    else:
        scene = mesh_snapshot(stages.pop())
        tile_checks = verify_live_scene(source_path,manifest,scene)
    refinements, custom_buildings, walkable = {}, set(), set()
    if campus_refinement:
        from ground_refinement import refine_ground
        from pavement_finish import finish_paving
        from specialty_buildings import refine_specialty_buildings
        from stadium_refinement import refine_stadiums

        print("Refining stairs and ground contact", flush=True)
        ground = refine_ground(scene,grid,scenery,survey,origin,source_path,features=features)
        print("Building the stadium and specialty structures", flush=True)
        stadium = refine_stadiums(scene,features,scenery,survey,origin)
        specialty = refine_specialty_buildings(scene,features,origin,survey=survey)
        refinements = dict(ground=ground,stadium=stadium,specialty_buildings=specialty,
                           pavement_materials=finish_paving(scene,origin,streetscape=streetscape))
        custom_buildings.update(stadium["features"])
        custom_buildings.update(specialty["excluded_features"])
        for detail in (ground,stadium,specialty):
            walkable.update(detail.get("walkable_nodes",()))
        if ground_photo_facades:
            from ground_photo_bancroft_entrance import replay_bancroft_entrance

            entrance = replay_bancroft_entrance(scene, origin, map_source)
            refinements["ground_photo_bancroft_entrance"] = entrance
            walkable.update(entrance["walkable_nodes"])
    campus_landmarks = None
    if campus_detail_replay is not None:
        from native_landmarks import refine_landmarks, wheeler_south_wall_ids
        from surveyed_crossings import add_sather_gate

        gate = add_sather_gate(scene, grid, origin, campus_detail_replay)
        if ground_photo_facades:
            from ground_photo_gate import apply_ground_photo_gate

            refinements["ground_photo_gate"] = apply_ground_photo_gate(
                scene, gate, campus_detail_replay/"sather-gate-survey", origin,
            )
        campus_landmarks = refine_landmarks(scene, features, manifest, map_source, campus_detail_replay/"south-hall-final")
        refinements.update(surveyed_crossings=crossings, sather_gate=gate, native_landmarks=campus_landmarks)
        walkable.update(gate["walkable_nodes"])
        walkable.update(campus_landmarks["walkable_nodes"])
        custom_buildings.update(campus_landmarks["excluded_features"])
    if area_refinements is not None:
        from native_art_practice import add_art_practice
        from native_crosswalk import add_big_c, add_north_gate_markings
        from native_landmarks import refine_campanile_clock

        surveyed_frontage = add_art_practice(scene, manifest, campus_detail_replay/"campus-art-bay-panels",
                                             wall_observations)
        refinements.update(art_practice=surveyed_frontage,
                           north_gate_markings=add_north_gate_markings(scene, origin),
                           big_c=add_big_c(scene,origin,area_refinements/"04",map_source),
                           campanile_clock=refine_campanile_clock(scene,manifest,area_refinements/"10"))
        if ground_photo_facades:
            from native_esplanade_trees import replay_esplanade_trees
            from native_mccone_canopy import replay_mccone_canopy

            refinements["mccone_south_canopy"] = replay_mccone_canopy(scene, manifest, area_refinements/"53")
            refinements["esplanade_trees"] = replay_esplanade_trees(
                scene, manifest, grid, scenery, survey, area_refinements/"48",
            )
    facade_hosts = [f for f in features if f[0] not in custom_buildings]
    if city is not None:
        facade_hosts = [f for f in facade_hosts if f[2].get("building") not in AUXILIARY]
    sections = list(BENCH["shell_sections"](scene,grid,facade_hosts,include_host_triangles=True))
    templates = refined_kit(expand(kits(root/"Shared assets"),art_directed=art_directed))
    mouths = recessed_kits(templates) if facade_detail else {}
    fitted_roofs = {(f["id"],i):piece["coordinated_roof"] for f in manifest["features"]
                    for i,piece in enumerate(f["pieces"]) if piece.get("coordinated_roof",{}).get("status")=="selected"}
    placed,anchors,walls = layout(sections,features,grid,scenery,survey,origin,{},
        {k:v.bounds for k,v in templates.items()},tags_only=True,catalog_data=authored,
        continuous_trim=True,art_directed=art_directed,planned_families=planned,
        roof_eaves={key:roof["eave_m"] for key,roof in fitted_roofs.items() if roof["shape"]!="stepped flat"},
        detailed=facade_detail,streetscape=streetscape)
    suppressed_walls = set()
    if campus_landmarks is not None:
        suppressed_walls = wheeler_south_wall_ids(walls, campus_landmarks, origin)
        removed = sum(p["wall"] in suppressed_walls for p in placed)
        campus_landmarks.update(wheeler_suppressed_walls=sorted(suppressed_walls), wheeler_suppressed_modules=removed)
        placed = [p for p in placed if p["wall"] not in suppressed_walls]
    photo_patches = []
    if ground_photo_facades:
        from ground_photo_facades import BANCROFT_ATTIC, merge_photo_cut, prepare_ground_photo

        photo_patches.append(prepare_ground_photo(scene, manifest, walls, placed, templates, wall_observations))
        photo_patches.append(prepare_ground_photo(
            scene, manifest, walls, placed, templates, wall_observations, record_path=BANCROFT_ATTIC,
        ))
        if area_refinements is not None:
            from native_birge_entry import prepare_birge_entry
            from native_california_hall import prepare_california_hall
            from native_hearst_mining_front import prepare_hearst_mining_front
            from native_physics_south import prepare_physics_south

            photo_patches.append(prepare_physics_south(
                scene, manifest, walls, placed, templates, wall_observations, area_refinements/"31",
                include_neighbor_bays=True,
            ))
            photo_patches.append(prepare_california_hall(
                scene, manifest, walls, placed, templates, wall_observations, area_refinements/"40",
            ))
            photo_patches.append(prepare_birge_entry(
                scene, manifest, walls, placed, templates, wall_observations, area_refinements/"47",
            ))
            photo_patches.append(prepare_hearst_mining_front(
                scene, manifest, walls, placed, templates, wall_observations, area_refinements/"49",
            ))
        refinements["ground_photo_facades"] = [patch[2] for patch in photo_patches]
    indexed = {w["id"]:w for w in walls}
    for item in placed:
        item["tile"] = indexed[item["wall"]]["tile"]
    allowed_inputs = {"mapped_use", "metric_mass", "street_context"}
    assert all(set(w["classifier"]["evidence"]) == allowed_inputs for w in walls)
    landmark_spec = json.loads(landmarks.read_text()) if landmarks else {"buildings": []}
    styled = {i for entry in landmark_spec["buildings"] for i in entry["ids"]}
    auto_entries, low_buildings = [], []
    if auto_styles:
        auto_entries, low_buildings = plan_by_height(json.loads(auto_styles.read_text()),walls,styled)
        styled |= {i for entry in auto_entries for i in entry["ids"]}
    targets = {w["id"] for w in walls if w["role"]=="front" and w["profile"]=="street_retail"
               and w["feature"] not in styled and w["id"] not in suppressed_walls}
    additions,masks,shops = shops_meshes(scene,dict(origin_m=origin.tolist(),walls=walls),targets,vary=True,
                                        streetscape=streetscape)
    placed = replace_modules(placed,walls,masks,templates)
    placed = [item for item in placed if item["feature"] not in styled]
    photo_report = []
    if photo_walls:
        placed, photo_report = mount_photos(photo_walls,scene,features,origin,placed)
        for row in photo_report:
            print(f"Photo wall: {row}",flush=True)
    if ground_photo_facades and area_refinements is not None:
        from native_campbell_colonnade import campbell_colonnade_stock_ids, replay_campbell_colonnade
        from native_evans_photo_replay import evans_photo_stock_ids, replay_evans_photo_facades
        from native_latimer_plaza import replay_latimer_plaza
        from native_valley_portals import replay_valley_north_portals, valley_portal_stock_ids
        from native_zellerbach_front import replay_zellerbach_upper, zellerbach_upper_stock_ids

        evans_suppressed = evans_photo_stock_ids(placed, origin)
        valley_suppressed = valley_portal_stock_ids(placed, origin)
        zellerbach_suppressed = zellerbach_upper_stock_ids(placed, origin, templates)
        campbell_suppressed = campbell_colonnade_stock_ids(placed, origin, templates)
        suppressed = evans_suppressed | valley_suppressed | zellerbach_suppressed | campbell_suppressed
        placed = [item for item in placed if item["id"] not in suppressed]
        refinements["latimer_north_plaza"] = replay_latimer_plaza(scene, manifest, placed, area_refinements/"44")
    recesses = None
    cut_areas = []
    if facade_detail:
        recesses, treated_walls, planned_area, openings, clashes = plan_recesses(placed,indexed,sections,templates,mouths)
        print(f"Fitting {openings:,} recessed openings on {treated_walls:,} walls",flush=True)
    for prefix, cutters, photo_evidence in photo_patches:
        for cutter in cutters:
            merge_photo_cut(recesses[prefix], [cutter])
        planned_area += photo_evidence["replaced_wall_m2"]
    for node,mesh,_ in additions:
        scene.add_geometry(mesh,node_name=node,geom_name=node)
    tags = {fid:meta for fid,_,meta in features}
    profiles = {w["feature"]:w["profile"] for w in walls if w["role"]=="front"}
    proxies, finishes, roofs = {}, {}, {}
    for fid,profile in profiles.items():
        seed = int(sha256(fid.encode()).hexdigest()[:8],16)
        if city is not None:
            finish = city.wall_finish(tags[fid],profile,seed)
        else:
            finish = authored_wall_role(tags[fid],profile,seed) if art_directed else wall_role(tags[fid],profile)
        for node in house_nodes(scene,fid):
            matrix,key = scene.graph[node]
            proxies[node] = (matrix,scene.geometry[key])
            finishes[node] = finish
            if art_directed:
                host=scene.geometry[key]
                up = host.face_normals[:,1]>1e-6
                areas = host.area_faces[up]
                slopes = (host.face_normals[up,1]<.982) & (host.face_normals[up,1]>.5)
                sloped = bool(len(areas) and areas[slopes].sum()>.46*areas.sum())
                roofs[node] = authored_roof_role(tags[fid],profile,sloped,seed)
    surface = tint_shell(scene,finishes,{node:role for node,_,role in additions},roof_roles=roofs,
                         recesses=recesses,cut_areas=cut_areas)
    landmark_report = []
    if landmarks:
        landmark_report = restyle_landmarks(surface,landmark_spec,features,origin,survey.ground,scenery.bounds)
        for row in landmark_report:
            print(f"Landmark: {row}",flush=True)
    auto_report = None
    if auto_styles:
        rows = restyle_landmarks(surface,{"buildings":auto_entries},features,origin,survey.ground,scenery.bounds)
        signs = add_shop_signs(surface,low_buildings,features,scenery.features,origin,survey.ground,scenery.bounds)
        auto_report = dict(by_style=dict(Counter(r["name"] for r in rows if r["status"]=="styled")),
                           low_buildings=len(low_buildings), sign_bands=signs)
        print(f"Styles by height: {auto_report}",flush=True)
    if facade_detail and abs(sum(cut_areas)-planned_area)>.002*planned_area:
        raise ValueError(f"Cut wall area {sum(cut_areas):.2f} m² disagrees with {planned_area:.2f} m² of openings")
    # Only split collision for nodes whose rendered wall finish actually became a separate mesh.
    names = set(surface.graph.nodes_geometry)
    proxies = {n:v for n,v in proxies.items() if n+"-wall-finish" in names or n+"-roof-finish" in names}
    if ground_photo_facades and area_refinements is not None:
        from native_hearst_mining_front import HOST as HEARST_MINING_HOST, match_hearst_mining_granite
        from native_library_roofs import replay_library_roofs

        refinements["hearst_mining_granite"] = match_hearst_mining_granite(surface, finishes[HEARST_MINING_HOST])
        refinements["library_roofs"] = replay_library_roofs(surface, proxies, manifest, area_refinements/"28")
        placed, refinements["evans_photo_facades"] = replay_evans_photo_facades(
            surface, placed, origin, proxies, finishes, map_source, campus_detail_replay/"berkeley-campus-evans-paired",
            already_suppressed=evans_suppressed,
        )
        refinements["valley_north_portals"] = replay_valley_north_portals(
            surface, placed, origin, proxies, map_source,
            area_refinements/"45"/"valley-north-portals-assembled.glb", suppressed_stock=valley_suppressed,
        )
        refinements["zellerbach_upper"] = replay_zellerbach_upper(
            surface, placed, origin, proxies, finishes, map_source,
            area_refinements/"51"/"upper-safety"/"zellerbach-upper.glb", suppressed_stock=zellerbach_suppressed,
        )
        campbell = replay_campbell_colonnade(
            surface, placed, origin, proxies, map_source, area_refinements/"50"/"campbell-north-patch.glb",
            suppressed_stock=campbell_suppressed,
        )
        refinements["campbell_north_colonnade"] = campbell
        walkable.update(campbell["walkable_nodes"])
    if canopy is not None:
        write_json(root/"survey-canopy.json",canopy)
    output = dest/("Measured scene.glb" if city is None else "City scene.glb")
    use = {p["kit"] for p in placed}
    assets = {k:templates[k] for k in use}
    final_scene = BENCH["extended_scene"](surface,assets,placed)
    source_manifest_hash = digest(source_path/"sources.json")
    if use_glb:
        source_hash = store_glb(final_scene,output)
        final_scene = trimesh.load_scene(output,process=False)
    else:
        source_hash = source_manifest_hash
    unsupported = wall_audit(final_scene,sections,indexed,placed)
    if unsupported:
        raise ValueError(f"Unsupported wall kit geometry: {unsupported[:10]}")
    # These texture names are authored by the procedural materials, kits, and map-ground renderer.
    textures = sorted({m.visual.material.name or "unnamed procedural material"
                       for m in final_scene.geometry.values() if m.visual.kind=="texture"})
    if any(name and name.startswith(("aerial_", "roofs_")) for name in textures):
        raise ValueError("The packed scene contains an aerial photograph")
    views = cameras(grid,survey,origin,anchors,indexed,areas=city.views if city is not None else None)
    if reported_camera:
        views["Reported view"] = [read(reported_camera)]
    write_json(root/"cameras.json",views)
    places = []
    if city is not None and not skip_studio:
        overview = views["Overview"]
        street = [v for name, poses in views.items() if name != "Overview" for v in poses if v["id"]=="Across sidewalk"]
        if not street and not generation_only:
            raise ValueError("No mapped frontage produced a walkable Studio starting view")
        title = city.title + (" - Streetscape" if streetscape else "")
        places.append(package(surface,title,root/"Roblox Studio",assets,placed,[*street,*overview],source_hash,
                              collision_proxies=proxies,walkable_nodes=walkable,spawn_view=street[0] if street else None,
                              overview_only=not street))
    elif campus_studio:
        title = "Berkeley Campus - Coordinated Roofs" if art_directed else "Berkeley Campus - Map and Lidar"
        if facade_detail:
            title = "Berkeley Campus - Detailed Facades"
        if campus_refinement:
            title = "Berkeley Campus - Paths and Landmarks"
        if streetscape:
            title = "Berkeley Campus - Streetscape"
        if campus_detail_replay is not None:
            title = "Berkeley Campus - Survey and Facade Detail"
        if ground_photo_facades:
            title = "Berkeley Campus - Ground Photo Detail"
        places.append(package(surface,title,root/"Roblox Studio"/"Campus",assets,placed,views["Campus"],source_hash,
                              collision_proxies=proxies,walkable_nodes=walkable,spawn_view=views["Sproul Plaza"][0]))
        if ground_photo_facades and area_refinements is not None:
            from native_bancroft_eave import replay_bancroft_eave
            from native_doe_north_portico import replay_doe_north_portico
            from native_physics_clerestory import replay_packed_physics_clerestory

            doe_portico = replay_doe_north_portico(places[-1], manifest, area_refinements/"54")
            bancroft_eave = replay_bancroft_eave(places[-1], manifest, area_refinements/"56")
            refinements["doe_north_portico"] = doe_portico
            refinements["bancroft_east_eave"] = bancroft_eave
            refinements["physics_south_clerestory"] = replay_packed_physics_clerestory(
                places[-1], manifest, area_refinements/"27",
            )
            suppressed = set(doe_portico["suppressed_stock_ids"]) | set(bancroft_eave["suppressed_stock_ids"])
            placed = [placement for placement in placed if placement["id"] not in suppressed]
    elif not skip_studio:
        title = "Berkeley Coordinated Roofs" if art_directed else "Berkeley Map and Lidar"
        places = package_areas(root,grid,surface,proxies,placed,assets,indexed,views,source_hash,title,walkable=walkable)
    paving_check = road_clearance(final_scene,scenery)
    updates = Counter(key for feature in manifest["features"] for piece in feature["pieces"]
                      for key in ("regularized_roof","regularized_eaves","fitted_parapet_levels","local_roof_details",
                                  "planar_shell_selection","preview_roof_stabilization","coordinated_roof")
                      if piece.get(key,{}).get("status")=="selected")
    photo_hosts = len({patch[2]["feature"] for patch in photo_patches})
    photo_hosts += len(refinements.keys() & {
        "evans_photo_facades", "latimer_north_plaza", "valley_north_portals",
        "mccone_south_canopy", "zellerbach_upper", "doe_north_portico", "campbell_north_colonnade",
    })
    photographed = [row for row in photo_report if row["status"]=="mounted"]
    receipt = dict(styles_by_height=auto_report, landmarks=landmark_report, photo_walls=photo_report, imagery_files=len(json.loads(photo_walls.read_text())["credits"]) if photo_walls else 0,
                   photographed_building_overrides=photo_hosts + len(photographed), building_materials="mapped tags and authored procedural material priors",
                   facade_evidence=sorted(allowed_inputs), reusable_layouts=len(layouts),
                   source_manifest_sha256=source_manifest_hash,
                   geometry_path="GLB research replay" if use_glb else "compiler to native MeshParts",
                   studio_places=[dict(path=str(place.relative_to(root)),sha256=digest(place)) for place in places],
                   facade_modules=len(placed), unsupported_facade_modules=len(unsupported), storefront_bays=shops,
                   mapped_doorways=sum(len(p.get("mapped_doors",[])) for f in manifest["features"] for p in f["pieces"]),
                   roof_updates=dict(updates), facade_families=dict(Counter(profiles.values())),
                   coordinated_roof_shapes=dict(Counter(r["shape"] for r in fitted_roofs.values())),
                   window_modules_by_kit=dict(Counter(p["kit"] for p in placed if p["id"].startswith("facade-")
                                                      and p["kit"] not in {"Entry","Storefront"})),
                   paving={k:paving_check[k] for k in ("total","paired","buried")},
                   texture_materials=textures, tile_checks=tile_checks)
    if use_glb:
        receipt["assembled_sha256"] = source_hash
    if "wall_observations" in manifest:
        surveyed = {feature["id"]: [band for piece in feature["pieces"] for band in piece.get("surveyed_wall_bands", ())]
                    for feature in manifest["features"]}
        surveyed = {fid: bands for fid, bands in surveyed.items() if bands}
        receipt["wall_observations"] = dict(manifest["wall_observations"], building_members=surveyed,
                                           buildings=len(surveyed), members=sum(map(len, surveyed.values())))
    if facade_detail:
        receipt["recessed_facades"] = dict(openings=openings,walls=treated_walls,
            recessed_modules=sum(p["kit"].startswith(DETAIL_PREFIX) for p in placed),
            doorways=sum(p["kit"].startswith(DETAIL_PREFIX) and p["kit"].endswith("Entry") for p in placed),
            approach_aligned_doors=sum("approachWay" in p for p in placed),
            adjacent_windows_suppressed=clashes,
            planned_area_m2=planned_area,cut_area_m2=sum(cut_areas))
    if campus_refinement:
        receipt["campus_refinement"] = refinements
    if streetscape:
        receipt["streetscape"] = dict(tagged_sidewalks=sidewalk_report, facade_cadence="family and wall role",
                                     gabled_roofs=sum(r["basis"]=="inferred elongated residential footprint"
                                                      for r in fitted_roofs.values()))
    if city is not None:
        receipt["city_profile"] = map_source["city_profile"]
        compiled = {feature["id"] for feature in manifest["features"]}
        mapped_tags = [tags for fid,_,tags in features if fid in compiled]
        receipt["map_inputs"] = dict(
            feature_count=len(compiled),
            features_with_mapped_height=sum(any(tags.get(key) for key in ("height","building:height","building:levels"))
                                           for tags in mapped_tags),
            building_types=dict(Counter(tags.get("building","unspecified") for tags in mapped_tags)),
        )
        receipt["city_buildings"] = [
            dict(id=fid, family=result["family"], composition_source=result.get("composition_source","mapped evidence"),
                 district=result.get("city_district"), use_group=result.get("city_style_group"),
                 **({"jev": result["jev"]} if "jev" in result else {}))
            for fid,result in sorted(planned.items()) if fid in compiled
        ]
    write_json(root/"Generation evidence.json",receipt)
    if city is not None:
        return receipt
    deliverables = (["[Full campus GLB](Rebuilt/Measured%20scene.glb)"] if use_glb else
                    [f"[{p.stem}]({p.relative_to(root).as_posix().replace(' ', '%20')})" for p in places])
    photo_summary = (
        "Measured ground-photo details are recorded separately from the procedural facades. "
        "The photographic references are used for geometry and are kept out of the exported place.\n\n"
        if ground_photo_facades else ""
    )
    (root/"Berkeley map and lidar build.md").write_text(
        "# Berkeley map and lidar build\n\n"
        "The build uses OpenStreetMap, lidar heights, mapped paving polygons, and shared procedural materials. "
        "The terrain colors come from mapped land use and paving. Mapped doors and paths provide site-specific "
        "entrance evidence. Other façade details are inferred from the wall geometry and street context.\n\n"
        f"{photo_summary}"
        f"The reopened export contains {receipt['tile_checks']['tiles']} tiles, "
        f"{receipt['tile_checks']['unique_building_features']} mapped building features, and "
        f"{receipt['facade_modules']:,} supported facade modules.\n\n"
        " · ".join(["[Generation evidence](Generation%20evidence.json)", *deliverables]) + "\n",
        encoding="utf-8")
    print(f"Rebuilt {receipt['tile_checks']['tiles']} tiles and {shops} storefront bays",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    parser.add_argument("--city-profile",type=Path,help="Build a photo-free city selection from a city facade profile")
    parser.add_argument("--jev-max-calls", type=int, metavar="N",
                        help="Fill missing SF building uses with cached Jev choices and at most N API attempts. "
                             "Use 0 for offline replay. Requires --city-profile. Default: fixed rules only.")
    parser.add_argument("--bounds",nargs=4,type=float,metavar=("WEST","SOUTH","EAST","NORTH"),
                        help="Build a different selection with the same city profile")
    studio = parser.add_mutually_exclusive_group()
    studio.add_argument("--skip-studio",action="store_true")
    studio.add_argument("--campus-studio",action="store_true",help="Package the full selection in one Studio place")
    parser.add_argument("--art-directed",action="store_true",help="Use broader precinct compositions and procedural finishes")
    parser.add_argument("--facade-detail",action="store_true",help="Generate recessed joinery and grouped facade bays")
    parser.add_argument("--campus-refinement",action="store_true",help="Fit local walking surfaces and mapped specialty structures")
    parser.add_argument("--streetscape",action="store_true",help="Fit tagged sidewalks and refine ground, facade rhythm, and inferred roofs")
    parser.add_argument("--road-details",action="store_true",help="Add inferred lanes, crosswalks, signals and guard rails")
    parser.add_argument("--photo-walls",type=Path,help="Mount rectified photos listed in this JSON on building walls")
    parser.add_argument("--landmarks",type=Path,help="Give listed buildings their own curtain wall on all sides")
    parser.add_argument("--auto-styles",type=Path,help="Pick facade styles for other buildings by their height")
    parser.add_argument("--roofer",type=Path,help="Fit native roof plane candidates from the cached lidar returns")
    parser.add_argument("--roof-guides",type=Path,help="Use source-matched photo-free roof candidates")
    parser.add_argument("--campus-detail-replay",type=Path,help="Replay supported Berkeley landmarks and surveyed crossings from the given artifact directory")
    parser.add_argument("--area-refinements",type=Path,help="Area review directory with the Big C trace; adds verified site detail")
    parser.add_argument("--wall-observations",type=Path,help="Fit Berkeley wall projections from source-matched lidar observations")
    parser.add_argument("--ground-photo-facades", action="store_true", help="Apply verified ground-photo exterior patches")
    parser.add_argument("--reported-camera",type=Path,help="Include a frozen Studio comparison camera")
    parser.add_argument("--reuse-geometry",action="store_true",help="Repack verified staged tile geometry")
    parser.add_argument("--generation-only",action="store_true",help="Keep an overview without a walking spawn when a city selection has no mapped frontage")
    parser.add_argument("--export-glb",action="store_true",help="Use the original GLB research and render workflow")
    args = parser.parse_args()
    if args.bounds is not None and args.city_profile is None:
        parser.error("--bounds requires --city-profile")
    city = load_city_profile(args.city_profile,bounds=args.bounds) if args.city_profile else None
    if args.jev_max_calls is not None:
        if city is None or not city.title.startswith("San Francisco"):
            parser.error("--jev-max-calls requires a San Francisco --city-profile")
        if args.jev_max_calls < 0:
            parser.error("--jev-max-calls requires a nonnegative integer")
        if args.reuse_geometry:
            parser.error("--jev-max-calls requires a fresh build so that facade geometry follows its decisions")
        city = replace(city, jev=JevBuildingUse(args.cache / "jev-building-use", args.jev_max_calls))
    if city is not None and (args.roofer or args.roof_guides):
        parser.error("--city-profile uses the global survey adapter")
    if city is None and args.facade_detail and not args.art_directed:
        parser.error("--facade-detail requires --art-directed")
    if args.streetscape and city is None and not args.facade_detail:
        parser.error("--streetscape requires --facade-detail or --city-profile")
    build(args.output,args.cache,args.skip_studio,art_directed=args.art_directed,roofer=args.roofer,
          roof_guides=args.roof_guides,reported_camera=args.reported_camera,reuse_geometry=args.reuse_geometry,
          campus_studio=args.campus_studio,facade_detail=args.facade_detail,campus_refinement=args.campus_refinement,
          city=city,streetscape=args.streetscape,export_glb=args.export_glb,generation_only=args.generation_only,
          wall_observations=args.wall_observations,campus_detail_replay=args.campus_detail_replay,
          area_refinements=args.area_refinements,ground_photo_facades=args.ground_photo_facades,
          road_details=args.road_details,photo_walls=args.photo_walls,
          landmarks=args.landmarks,auto_styles=args.auto_styles)
