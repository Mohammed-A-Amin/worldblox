"""Compile a regional scene and a set of independently inspectable Roblox import tiles."""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path

import numpy as np
import shapely
import trimesh

from .appearance import RoofAtlas
from .buildings import DEFAULT_POLICY, build_building, open_pillar_shelter
from .canopy import infer_survey_canopy
from .entrances import check_overhead_grades, entrance_grades, recess_access_points, render_entrances
from .export import add_local, individual_meshes, mesh_snapshot, scenery_groups, store_glb, write_json
from .facades import apply_facade
from .grid import BERKELEY, METERS_PER_STUD, Grid
from .groundcover import apply_groundcover, ground_detail_domain
from . import brick
from .mapdata import attached_path_canopies, build_scenery, door_approaches, load_map
from .passages import passage_shell
from .policy import read_program
from .raster_pair import RasterPairSurvey
from .wall_bands import WallBands
from .walking_decks import deck_paths, fit_deck
from .roof_fit import (
    RoofGuides, fit_eave_levels, fit_observed_roof, load_roof_cells, regularize_roof_eaves,
    regularize_roof_plane, resolve_local_roof_heights, select_planar_shell,
    stabilize_rough_roof,
)
from .roof_composition import compose_roof
from .studio import write_helpers
from .survey import prepare_survey
from .terrain import ground_grid, terrain_mesh


def load_policy(path, grid=None, survey=None):
    if path is None:
        return DEFAULT_POLICY
    program = json.loads(Path(path).read_text())
    if "region_scope" in program:
        if grid is None or survey is None:
            raise ValueError("A regional program requires its geographic and survey context")
        from .region_calibration import validate_scope

        validate_scope(program, grid, survey.provenance)
    return read_program(program)


def place_features(features, grid):
    """One owner per source component, including those spanning several tiles."""
    result = defaultdict(list)
    for ident, polygon, tags in features:
        clipped = polygon.intersection(grid.polygon)
        parts = [
            p
            for p in shapely.get_parts(clipped)
            if p.geom_type == "Polygon" and p.area > 0.05
        ]
        if not parts:
            continue
        point = max(parts, key=lambda p: p.area).representative_point()
        col = min(grid.cols - 1, int(point.x // grid.tile_size))
        row = min(grid.rows - 1, int(point.y // grid.tile_size))
        result[row, col].append((ident, parts, tags, not grid.polygon.covers(polygon)))
    return result


def compile_region(
    grid,
    survey,
    features,
    scenery,
    map_source,
    output,
    policy,
    *,
    registered_facades=False,
    survey_canopy=False,
    canopy_over_paths=False,
    fit_ground=False,
    fit_ground_preserve_routes=False,
    ground_detail=False,
    fit_roofs=False,
    regularize_roofs=False,
    preview_roofs=False,
    roof_families=None,
    streetscape_roofs=False,
    fit_walking_decks=False,
    scene_sink=None,
    write_glb=True,
    wall_observations=None,
    roof_guides=None,
    select_planar_roofs=False,
    roof_observations=None,
):
    if not write_glb and scene_sink is None:
        raise ValueError("An in-memory build requires a scene sink")
    select_planar_roofs = select_planar_roofs or roof_observations is not None
    if select_planar_roofs and roof_guides is None:
        raise ValueError("Selecting planar roofs requires source-matched roof guides")
    fit_ground = fit_ground or fit_ground_preserve_routes
    if fit_ground and not callable(getattr(survey, "ground_observations", None)):
        raise ValueError(
            "Terrain fitting requires direct ground observations from the survey adapter"
        )
    output.mkdir(parents=True, exist_ok=True)
    tiles_dir = output / "tiles"
    if write_glb:
        tiles_dir.mkdir(exist_ok=True)
    heights_dir = output / "terrain"
    heights_dir.mkdir(exist_ok=True)
    canopy_report = None
    if survey_canopy or canopy_over_paths:
        scenery, canopy_report = infer_survey_canopy(
            grid, survey, features, scenery, over_paths=canopy_over_paths
        )
        write_json(output / "survey-canopy.json", canopy_report)
    canopies = attached_path_canopies(features, scenery)
    footprints = shapely.STRtree([p for _, p, _ in features])
    decks = deck_paths(features, scenery) if fit_walking_decks else {}
    groups = place_features(features, grid)
    door_grids = {}

    def regional_ground(tile):
        return ground_grid(
            tile.bounds,
            survey,
            fit_ground=fit_ground,
            route_scenery=scenery if fit_ground_preserve_routes else None,
        )

    def ground_at_doors(tile):
        samples = regional_ground(tile)
        door_grids[tile.key] = samples
        return samples

    door_grades = entrance_grades(
        grid, survey, scenery.entrances, grid_for_tile=ground_at_doors
    )
    approach_ways = door_approaches(scenery, door_grades, survey)
    check_overhead_grades(scenery.entrances, door_grades, features, grid, survey)
    # Monitor absolute height in the manifest, keep Roblox and GLB heights near the origin.
    za, xa = np.mgrid[0 : grid.height : 20, 0 : grid.width : 20]
    datum = float(np.floor(np.nanmin(survey.ground(xa, za))))
    center = np.array([grid.width / 2, datum, grid.height / 2])
    guides = (
        RoofGuides(roof_guides, map_source, survey, center, allow_glb=write_glb)
        if roof_guides is not None else None
    )
    lidar_only_guides = guides is not None and "naip" not in survey.provenance
    roof_cells, cells_digest = load_roof_cells(roof_observations, grid, guides, survey, map_source) if roof_observations is not None else (None,None)
    fit_roofs = fit_roofs or regularize_roofs or guides is not None
    prepared_decks = {}
    deck_surfaces = defaultdict(list)
    for fid, polygons, tags, clipped in (item for group in groups.values() for item in group):
        if fid not in decks or clipped or len(polygons) != 1:
            continue
        poly = polygons[0]
        pieces, meta = build_building(poly, tags, survey, policy)
        if registered_facades:
            pieces, meta = apply_facade(fid, grid, survey, pieces, meta)
        if len(pieces) != 1 or pieces[0][0] != "building":
            continue
        mesh, deck = fit_deck(pieces[0][1], poly, decks[fid], survey)
        meta["walking_deck"] = deck
        if deck["status"] == "fitted":
            top = mesh.vertices[:len(mesh.vertices)//2, 1]
            meta.update(roof_method="surveyed walking deck", min_roof_elevation_m=float(top.min()),
                        max_roof_elevation_m=float(top.max()))
            for way in deck["paths"]:
                deck_surfaces[way].append((poly, deck))
        prepared_decks[fid] = ([("building", mesh)], meta)
    if deck_surfaces:
        scenery = replace(scenery, deck_surfaces=deck_surfaces)
    assembled = trimesh.Scene()
    tile_reports, feature_reports = [], []
    walls = WallBands(wall_observations, map_source, survey, grid) if wall_observations else None
    roof_methods = Counter()
    brick_samples = brick.paving_samples(grid, scenery, survey)
    brick_rgb = brick.palette(brick_samples)
    for tile in grid.tiles():
        local = trimesh.Scene()
        x, z, e, s = tile.bounds
        origin = np.array([x, datum, z])

        def add(mesh, name):
            add_local(local, assembled, mesh, tile.key + "_" + name, origin, center)

        samples = door_grids.pop(tile.key, None)
        if samples is None:
            samples = regional_ground(tile)
        grass = ground_detail_domain(scenery, tile) if ground_detail and "naip" in survey.provenance else None
        terrain, heights = terrain_mesh(
            tile, survey, post_grid=samples, ground_detail=ground_detail, grass_domain=grass
        )
        add(terrain, "ground")
        np.save(heights_dir / (tile.key + ".npy"), heights, allow_pickle=False)
        pending = []
        roof_meshes = []
        for fid, polygons, tags, clipped in groups[tile.row, tile.col]:
            piece_stats = []
            for k, poly in enumerate(polygons):
                guide = None
                if fid in prepared_decks:
                    pieces, meta = prepared_decks[fid]
                else:
                    pieces, meta = build_building(
                        poly, tags, survey, policy, complete_footprint=not clipped
                    )
                    if registered_facades and not clipped:
                        pieces, meta = apply_facade(fid, grid, survey, pieces, meta)
                if (fit_roofs and meta.get("walking_deck", {}).get("status") != "fitted"
                        and not meta.get("surface_predates_building")
                        and len(pieces) == 1 and pieces[0][0] == "building"):
                    guide = guides.get(fid) if guides else None
                    mesh, fit = fit_observed_roof(pieces[0][1], poly, survey, guide)
                    pieces = [("building", mesh)]
                    meta["roof_fit"] = fit
                    if fit["status"] == "fitted":
                        # Ordinary shells store their roof vertices before their paired floor.
                        top = mesh.vertices[: len(mesh.vertices) // 2, 1]
                        meta["min_roof_elevation_m"] = float(top.min())
                        meta["max_roof_elevation_m"] = float(top.max())
                        if regularize_roofs and not clipped and fid not in canopies:
                            mesh, plane = regularize_roof_plane(mesh, poly, survey, tags)
                            meta["regularized_roof"] = plane
                            eaves = {"status": "covered_by_roof_plane"}
                            if plane["status"] != "selected":
                                mesh, eaves = regularize_roof_eaves(mesh, poly, survey, tags)
                            meta["regularized_eaves"] = eaves
                            levels = {"status": "covered_by_roof_plane"}
                            if plane["status"] != "selected":
                                mesh, levels = fit_eave_levels(mesh, poly, survey, tags)
                            meta["fitted_parapet_levels"] = levels
                            if "selected" in (plane["status"],eaves["status"],levels["status"]):
                                pieces = [("building", mesh)]
                                top = mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:, 1] > 1e-8]), 1]
                                method = ("guarded low-slope survey plane" if plane["status"] == "selected"
                                          else "airborne surface with locally supported eaves")
                                meta.update(roof_method=method,
                                            min_roof_elevation_m=float(top.min()),
                                            max_roof_elevation_m=float(top.max()))
                if (tags.get("amenity") == "shelter" and not clipped and not registered_facades
                        and len(pieces) == 1 and len(footprints.query(poly.buffer(1), predicate="intersects")) == 1):
                    shelter = open_pillar_shelter(poly, tags, survey, pieces[0][1])
                    if shelter is not None:
                        roof, posts = shelter
                        pieces = [("building", roof), ("shelter_posts", posts)]
                        meta["open_shelter"] = {"source": "mapped roof and shelter",
                            "estimated_posts": 4, "estimated_post_radius_m": 0.09,
                            "estimated_roof_thickness_m": 0.25}
                if fid in canopies and len(pieces) == 1 and pieces[0][0] == "building":
                    # The ordinary shell stores each lower vertex directly after the top half.
                    mesh = pieces[0][1]
                    half = len(mesh.vertices) // 2
                    lift = 0.0
                    if (
                        meta["roof_method"] == "tag or height prior"
                        and not fit_roofs
                        and not any(
                            key in tags
                            for key in ("height", "maxheight", "building:levels")
                        )
                    ):
                        # Anchor a height prior above the high side of a sloping passage.
                        roof = mesh.vertices[:half]
                        grade = survey.ground(roof[:, 0], roof[:, 2])
                        lift = max(
                            0.0, float(np.max(grade + 0.20 + 2.10 + 0.25 - roof[:, 1]))
                        )
                        mesh.vertices[:half, 1] += lift
                    mesh.vertices[half:, 1] = mesh.vertices[:half, 1] - 0.25
                    meta["min_roof_elevation_m"] += lift
                    meta["max_roof_elevation_m"] += lift
                    meta["open_canopy"] = {
                        **canopies[fid],
                        "estimated_thickness_m": 0.25,
                        "estimated_roof_lift_m": lift,
                    }
                if (regularize_roofs and not clipped and fid not in canopies and fid not in decks
                        and tags.get("amenity") != "shelter" and len(pieces) == 1
                        and meta.get("roof_fit", {}).get("status") == "fitted"
                        and meta.get("regularized_roof", {}).get("status") != "selected"):
                    mesh, detail = resolve_local_roof_heights(pieces[0][1], poly, survey, tags)
                    meta["local_roof_details"] = detail
                    if detail["status"] == "selected":
                        pieces = [("building", mesh)]
                        top = mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:, 1] > 1e-8]), 1]
                        meta.update(min_roof_elevation_m=float(top.min()), max_roof_elevation_m=float(top.max()))
                if (lidar_only_guides and select_planar_roofs and guide is not None and not clipped
                        and len(polygons) == len(pieces) == 1 and pieces[0][0] == "building"
                        and meta.get("facade", "").startswith("exterior shell")
                        and not any(k in meta for k in ("open_canopy", "walking_deck", "open_shelter"))):
                    # Fit the shell before building mapped entrances and passages on it.
                    mesh, selection = select_planar_shell(pieces[0][1], guide, poly, survey)
                    meta["planar_shell_selection"] = {**selection, "evidence": "lidar_surface_raster"}
                    if selection["status"] == "selected":
                        pieces = [("building", mesh)]
                        top = mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:, 1] > 1e-8]), 1]
                        meta.update(roof_method="native planar survey reconstruction",
                                    min_roof_elevation_m=float(top.min()), max_roof_elevation_m=float(top.max()))
                if (roof_families and fid in roof_families and not clipped and len(pieces)==1
                        and len(polygons)==1 and pieces[0][0]=="building"
                        and meta.get("planar_shell_selection",{}).get("status")!="selected"
                        and meta.get("facade", "").startswith("exterior shell")
                        and not any(k in meta for k in ("open_canopy","open_shelter","walking_deck"))):
                    mesh, roof = compose_roof(pieces[0][1],poly,tags,survey,roof_families[fid],
                                              stale=meta.get("surface_predates_building",False),
                                              streetscape=streetscape_roofs)
                    meta["coordinated_roof"] = roof
                    if roof["status"]=="selected":
                        pieces = [("building",mesh)]
                        meta.update(roof_method="coordinated architectural roof", min_roof_elevation_m=roof["eave_m"],
                                    max_roof_elevation_m=roof["roof_range_m"][1])
                if (preview_roofs and not clipped and len(pieces)==1 and pieces[0][0]=="building"
                        and meta.get("roof_fit",{}).get("status")=="fitted"
                        and meta.get("planar_shell_selection",{}).get("status")!="selected"
                        and meta.get("coordinated_roof",{}).get("status")!="selected"
                        and not any(k in meta for k in ("open_canopy","open_shelter","walking_deck"))):
                    mesh, stabilized = stabilize_rough_roof(pieces[0][1],poly,survey,tags)
                    meta["preview_roof_stabilization"] = stabilized
                    if stabilized["status"]=="selected":
                        pieces = [("building",mesh)]
                        top = mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:,1]>1e-8]),1]
                        meta.update(roof_method="simplified lidar roof preview", min_roof_elevation_m=float(top.min()),
                                    max_roof_elevation_m=float(top.max()))
                if scenery.passage_links and len(pieces) == 1 and pieces[0][0] == "building":
                    mesh, passages = passage_shell(pieces[0][1], poly, survey, scenery)
                    if passages:
                        pieces[0] = ("building", mesh)
                        meta["pedestrian_passages"] = passages
                if fid in scenery.entrances:
                    relief, observations = render_entrances(
                        scenery.entrances[fid], poly, door_grades, pieces[0][1]
                    )
                    if len(pieces) == 1 and pieces[0][0] == "building":
                        carved, access = recess_access_points(
                            scenery.entrances[fid], poly, door_grades, pieces[0][1]
                        )
                        if access:
                            pieces[0] = ("building", carved)
                            meta["mapped_access_points"] = access
                    for record in observations:
                        if record["osm_node"] in approach_ways:
                            record["threshold_approach_way"] = approach_ways[record["osm_node"]]
                    if relief is not None:
                        pieces.append(("mapped_doors", relief))
                        meta["mapped_doors"] = observations
                if "naip" in survey.provenance:
                    meta["roof_color"] = (
                        "projected NAIP RGB, including shadows and occlusions"
                    )
                if walls and not clipped and meta.get("facade", "").startswith("exterior shell"):
                    members, records = walls.generate(fid, poly, pieces[0][1], meta["min_roof_elevation_m"])
                    if members:
                        pieces.append(("surveyed_wall_bands", trimesh.util.concatenate(members)))
                        meta["surveyed_wall_bands"] = records
                if (
                    select_planar_roofs
                    and not lidar_only_guides
                    and not clipped
                    and len(polygons) == 1
                    and len(pieces) == 1
                    and pieces[0][0] == "building"
                    and meta.get("facade", "").startswith("exterior shell")
                    and not any(
                        key in meta
                        for key in (
                            "mapped_access_points",
                            "open_canopy",
                            "walking_deck",
                            "pedestrian_passages",
                            "open_shelter",
                        )
                    )
                    and meta.get("roof_fit", {}).get("status") == "fitted"
                ):
                    cells = (
                        None
                        if roof_cells is None
                        else roof_cells.get(fid, np.empty((0, 3)))
                    )
                    mesh, selection = select_planar_shell(
                        pieces[0][1], guide, poly, survey, cells
                    )
                    selection["evidence"] = (
                        "primary_return_cells"
                        if roof_cells is not None
                        else "surface_raster"
                    )
                    meta["planar_shell_selection"] = selection
                    if selection["status"] == "selected":
                        pieces = [("building", mesh)]
                        top = mesh.vertices[
                            np.unique(mesh.faces[mesh.face_normals[:, 1] > 1e-8]), 1
                        ]
                        meta.update(
                            roof_method="native planar survey reconstruction",
                            min_roof_elevation_m=float(top.min()),
                            max_roof_elevation_m=float(top.max()),
                        )
                for j, (material, mesh) in enumerate(pieces):
                    pending.append((fid, k, j, material, mesh))
                    if material == "building":
                        roof_meshes.append(mesh)
                piece_stats.append(meta)
                roof_methods[meta["roof_method"]] += 1
            feature_reports.append(
                {
                    "id": fid,
                    "name": tags.get("name"),
                    "owner": tile.key,
                    "clipped_at_selection": clipped,
                    "pieces": piece_stats,
                }
            )
        atlas = (
            RoofAtlas(tile, roof_meshes, survey)
            if roof_meshes and "naip" in survey.provenance
            else None
        )
        for fid, k, j, material, mesh in pending:
            if material == "building" and atlas is not None:
                mesh = atlas.apply(mesh)
            for part, subset in enumerate(individual_meshes(mesh)):
                add(subset, f"{fid.replace(':', '_')}_{k}_{j}_{part}_{material}")
        for i, (material, mesh) in enumerate(
            scenery_groups(build_scenery(scenery, tile.polygon, survey, heights))
        ):
            if material == "brick" and mesh.visual.kind != "texture":
                mesh = brick.finish(mesh, brick_rgb, tile_origin=origin)
            add(
                apply_groundcover(mesh, tile, terrain, material, survey),
                f"{material}_{i}",
            )
        tile_files = {}
        if write_glb:
            filename = tile.key + ".glb"
            tile_files = {"glb": "tiles/" + filename, "sha256": store_glb(local, tiles_dir / filename)}
        tile_reports.append(
            {
                "id": tile.key,
                "bounds_east_south_m": list(tile.bounds),
                **tile_files,
                "translation_in_assembled_m": (origin - center).tolist(),
                "ground_posts": list(heights.shape),
                "meshes": len(local.geometry),
                "triangles": sum(len(m.faces) for m in local.geometry.values()),
            }
        )
        print(f"{tile.key}  {tile_reports[-1]['triangles']:,} triangles", flush=True)
    if scene_sink is not None:
        scene_sink(assembled)
    assembly_files = {}
    if write_glb:
        model = output / "campus.glb"
        assembly_files = {"assembly": model.name, "assembly_sha256": store_glb(assembled, model),
                          "assembly_bytes": model.stat().st_size}
    info = {
        "schema": 1,
        "bounds_wsen": grid.bounds,
        "width_m": grid.width,
        "height_m": grid.height,
        "tile_size_m": grid.tile_size,
        "columns": grid.cols,
        "rows": grid.rows,
        "meters_per_stud": METERS_PER_STUD,
        "axes": "X east, Y up, Z south",
        "assembled_origin_east_up_south_m": center.tolist(),
        **assembly_files,
        "policy": asdict(policy),
        "tiles": tile_reports,
        "features": feature_reports,
    }
    if fit_ground:
        info["terrain_fit"] = "shared Huber fit to measured ground cells, fixed tile borders (v1)"
    if fit_ground_preserve_routes:
        info["terrain_fit_route_constraint"] = "Preserve existing terrain facets at fixed-height route footprints and overlapping fixed surfaces of the same material (v1)"
    if ground_detail:
        info["ground_detail"] = "Synthesized vegetation detail from aerial colour, near-infrared support and mapped land cover (v2)"
    if fit_roofs:
        info["roof_fit"] = {
            "method": "Huber fit on corroborated direct roof observations (v1)",
            "native_guide_receipt_sha256": guides.digest if guides else None,
            "roof_observations_sha256": cells_digest,
        }
    if walls:
        info["wall_observations"] = {
            "primary_sha256": walls.source_digest, "edge_index_sha256": walls.geometry_digest,
            "inferred": "rectangular section, back attachment, material and finish",
        }
    if canopy_report is not None:
        info["survey_canopy"] = {
            "report": "survey-canopy.json",
            "crowns": len(canopy_report["accepted"]),
        }
    if canopy_over_paths:
        info["survey_canopy"]["pedestrian_overhang"] = "measured vegetation and walking clearance (v1)"
    write_json(output / "manifest.json", info)
    if write_glb:
        write_helpers(output, info)
    write_json(
        output / "sources.json", {"map": map_source, "survey": survey.provenance,
                                 "brick_finish": {"rgb": list(brick_rgb), "sampled_features": brick_samples,
                                                 "course_dimensions_m_assumed": [.20, .10]}}
    )
    write_json(
        output / "quality.json",
        {
            "features": len(feature_reports),
            "roof_methods": dict(roof_methods),
            "mesh_count": len(assembled.geometry),
            "triangles": sum(t["triangles"] for t in tile_reports),
            "largest_mesh_triangles": max(
                len(m.faces) for m in assembled.geometry.values()
            ),
            "mapped_doors": sum(
                len(p.get("mapped_doors", []))
                for f in feature_reports
                for p in f["pieces"]
            ),
            "unregistered_facades": sum(
                m.get("facade", "").startswith("exterior shell")
                for f in feature_reports
                for m in f["pieces"]
            ),
        },
    )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        default=BERKELEY,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    parser.add_argument("--roof-observations", type=Path, help="Use source-matched metric roof cells for complete planar-shell selection")
    parser.add_argument("--select-planar-roofs", action="store_true", help="Select complete native roof shells using interior and eave survey measurements")
    parser.add_argument("--wall-observations", type=Path, help="Fit projecting facade bands from source-matched wall survey strips")
    parser.add_argument("--survey-rasters", nargs=2, type=Path, metavar=("GROUND_DIR","SURFACE_DIR"),
                        help="Use aligned, checksum-pinned local metric ground and surface snapshots")
    parser.add_argument("--fit-walking-decks", action="store_true",
                        help="Fit mapped outdoor upper-level decks where native survey observations support them")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("build/berkeley"))
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--survey-canopy",
        action="store_true",
        help="Infer additional crowns from primary surface heights and near-infrared imagery",
    )
    parser.add_argument(
        "--canopy-over-paths", action="store_true",
        help="Infer survey crowns and allow measured foliage above ordinary pedestrian paths",
    )
    parser.add_argument(
        "--fit-ground", action="store_true",
        help="Fit existing terrain triangles to the survey adapter's direct bare-earth measurements",
    )
    parser.add_argument(
        "--fit-ground-preserve-routes", action="store_true",
        help="Fit measured ground while keeping the original terrain under fixed-height routes and crossings",
    )
    parser.add_argument("--ground-detail", action="store_true",
                        help="Add close-range grass texture where compatible aerial bands show vegetation")
    parser.add_argument(
        "--fit-roofs", action="store_true",
        help="Fit measured roof heights at fixed topology where a vegetation screen is available",
    )
    parser.add_argument(
        "--roof-guides", type=Path,
        help="Optional source-matched native solids used where measurements agree",
    )
    parser.add_argument("--low-relief-paving", action="store_true",
                        help="Drape ordinary pavement close to the terrain on the shared terrain facets")
    parser.add_argument("--regional-evidence", action="store_true",
                        help="Replay regional research using available local surveys and registered facades")
    parser.add_argument("--trial-path-entrances", action="store_true",
                        help="Test estimated recesses at mapped path endpoints with unspecified doors")
    parser.add_argument("--roblox-native", action="store_true",
                        help="Package generated terrain and buildings directly into a local Studio place")
    args = parser.parse_args()
    grid = Grid(args.bounds)
    if args.output.exists():
        parser.error(
            f"Existing output {args.output}; provide a fresh output directory for this build."
        )
    survey = prepare_survey(grid, args.cache / "worldblox",
                           source="auto" if args.regional_evidence else "global")
    if args.survey_rasters:
        survey = RasterPairSurvey(grid, survey, *args.survey_rasters)
    features, scenery, src = load_map(grid, args.cache / "osm", path_entries=args.trial_path_entrances,
                                         building_passages=not args.regional_evidence)
    scenery.low_relief_paving = args.low_relief_paving
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix=".worldblox-"
    ) as tmp:
        stage = Path(tmp) / "scene"
        scenes = []
        info = compile_region(
            grid,
            survey,
            features,
            scenery,
            src,
            stage,
            load_policy(args.policy, grid, survey),
            registered_facades=args.regional_evidence,
            survey_canopy=args.survey_canopy,
            canopy_over_paths=args.canopy_over_paths,
            fit_ground=args.fit_ground,
            fit_ground_preserve_routes=args.fit_ground_preserve_routes,
            ground_detail=args.ground_detail,
            fit_roofs=args.fit_roofs,
            fit_walking_decks=args.fit_walking_decks,
            wall_observations=args.wall_observations,
            roof_guides=args.roof_guides,
            select_planar_roofs=args.select_planar_roofs,
            roof_observations=args.roof_observations,
            write_glb=not args.roblox_native,
            scene_sink=scenes.append if args.roblox_native else None,
        )
        product = "campus.glb"
        if args.roblox_native:
            from .studio_preview import pack_compiled_region
            from .verify import verify_live_scene

            scene = mesh_snapshot(scenes.pop())
            verify_live_scene(stage, info, scene)
            with (stage / "sources.json").open("rb") as source:
                source_sha = file_digest(source, "sha256").hexdigest()
            product = "Roblox Studio/Worldblox Region.rbxlx"
            pack_compiled_region(scene, stage / product, source_sha)
        stage.rename(args.output)
    print(f"{len(info['tiles'])} tiles -> {args.output / product}", flush=True)


if __name__ == "__main__":
    main()
