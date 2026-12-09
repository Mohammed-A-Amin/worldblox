"""Grade delivered native campus geometry and enumerate all building audit packets."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import re

import numpy as np
import shapely
import trimesh

from benchmark_native import geometry_columns, load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.roof_fit import roof_observation_mask
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def stats(predicted, observed):
    hit = np.isfinite(predicted)
    error = np.abs(predicted[hit] - observed[hit])
    result = {"eligible": int(len(observed)), "hit": int(hit.sum())}
    if len(error):
        result.update(mae_m=float(error.mean()), p90_m=float(np.quantile(error, .9)),
                      within_0_5m=int(np.count_nonzero(error <= .5)))
    return result


def building_triangles(package, features, origin, replacements):
    metadata, layout, blobs, images, _ = package
    scale = metadata["metersPerStud"]
    pattern = re.compile(
        r"^r\d+_c\d+_(.+?)(?:_\d+_\d+_\d+_building(?:-(?:roof|wall)-finish|_(?:clay_tile|membrane_roof)-roof-finish|_open_walk_(?:roof|timber))?|_\d+_ground_photo_.+|_landmark_.+|_special-.+)$"
    )
    aliases = {f["id"].replace(":", "_"): f["id"] for f in features}
    groups = defaultdict(list)
    nodes = defaultdict(set)
    for entry in metadata["meshes"]:
        name = entry["node"]
        if entry.get("collisionProxy") or name.startswith("Kit-"):
            continue
        match = pattern.fullmatch(name)
        fid = replacements.get(name)
        if fid is None and match:
            fid = aliases.get(match[1])
        if fid is None:
            continue
        positions, *_ = geometry_columns(entry, blobs[entry["key"]])
        tri = (positions.astype(float) + entry["center"]) * scale + origin
        groups[fid].append(tri)
        nodes[fid].add(name)
    placements = Counter(p["wall"].rsplit("-", 2)[0] for p in layout["modules"])
    summary = dict(mesh_chunks=len(blobs), images=len(images), triangles=metadata["triangles"],
                   chunks_walkable=sum(bool(m.get("walkable")) for m in metadata["meshes"]),
                   modules=len(layout["modules"]), bounds_studs=metadata["bounds"])
    return groups, nodes, placements, summary


def packets(features, tiles, limit=100):
    """Retain all tile IDs and split dense tiles into more local inspection batches."""
    groups = defaultdict(list)
    for feature in features:
        groups[feature["tile"]].append(feature["id"])
    jobs = [(key, sorted(groups[key])) for key in sorted(tiles)]
    while len(jobs) < limit:
        largest = max(range(len(jobs)), key=lambda i: len(jobs[i][1]))
        key, ids = jobs[largest]
        if len(ids) < 2:
            break
        pivot = len(ids) // 2
        jobs[largest:largest + 1] = [(key, ids[:pivot]), (key, ids[pivot:])]
    return [dict(packet=i, tile=key, building_ids=ids) for i, (key, ids) in enumerate(jobs, 1)]


def audit(build, cache, inventory, replacements, output):
    manifest = read(build/"Rebuilt/geometry/manifest.json")
    receipt = read(build/"Generation evidence.json")
    grid = Grid(manifest["bounds_wsen"])
    place = once(build)
    with place.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if digest != receipt["studio_places"][0]["sha256"]:
        raise ValueError("Native place is different from the generator receipt")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    rows = manifest["features"]
    refinements = receipt.get("campus_refinement", {})
    aliases = {}
    for edit in refinements.get("specialty_buildings", {}).get("edits", ()):
        for old in edit.get("removed_feature_shells", ()):
            if old != edit["feature"]:
                aliases[old] = edit["feature"]
    named_components = {
        "doe_north_portico": "mesh_triangles",
        "bancroft_east_eave": "added_native_nodes",
        "physics_south_clerestory": "nodes",
        "zellerbach_upper": "visual_nodes",
        "mccone_south_canopy": "nodes",
    }
    component_owners = {
        node: refinements[key]["feature"] for key, field in named_components.items() if key in refinements
        for node in refinements[key][field]
    }
    # The stadium compiler emits this mapped building as a named part of its parent stadium.
    for part in ("floor", "glazing", "mullions", "roof", "supports"):
        component_owners[f"r03_c10_r1734979.0_special-stadium-press-{part}"] = "w621412774"
    replacements = {**component_owners, **replacements}
    triangles, nodes, placements, native = building_triangles(load_place(place), rows, origin, replacements)
    source_features, scenery, _ = load_map(grid, cache/"osm", building_passages=True)
    plants = {"tree", "grove"}
    tree_cover = shapely.union_all([f.geometry for f in scenery.features if f.kind in plants])
    footprints = {fid: poly for fid, poly, _ in source_features}
    survey = prepare_survey(grid,cache/"worldblox",source="alameda",imagery=False)
    historical = {item["id"]:item.get("independent_roof", {}) for item in read(inventory/"buildings.json")["features"]}
    facade_records = read(inventory/"facades.json")
    results = []
    for feature in rows:
        fid = feature["id"]
        built_as = aliases.get(fid, fid)
        record = dict(id=fid, name=feature["name"], tile=feature["owner"],
                      native_shell_nodes=len(nodes[fid]), procedural_modules=placements[fid],
                      built_as_feature=built_as,
                      native_shell_nodes_after_aliases=len(nodes[built_as]),
                      historical_independent_facade_faces=facade_records.get(fid,{}).get("faces_with_independent_measurements",0),
                      roof_methods=sorted({piece["roof_method"] for piece in feature["pieces"]}))
        if fid in footprints:
            polygon = footprints[fid].intersection(grid.polygon).buffer(-.75)
            if not polygon.is_empty:
                xy = raster_centers(polygon.bounds, 1., (.5,.5))
                xy = xy[shapely.contains_xy(polygon,*xy.T)]
                older = survey.reference_surface(*xy.T)
                ground = survey.ground(*xy.T)
                support = roof_observation_mask(survey, xy)
                keep = np.isfinite(older) & (older > ground + 1.4)
                if support is not None:
                    keep &= support
                if not tree_cover.is_empty:
                    keep &= ~shapely.intersects_xy(tree_cover,*xy.T)
                older = older[keep]
                offset = (historical.get(fid) or {}).get("older_minus_primary_ground_m")
                if offset is not None:
                    older = older - offset
                predicted = np.full(len(older), np.nan)
                if len(older) and triangles[built_as]:
                    verts = np.concatenate(triangles[built_as]).reshape(-1,3)
                    mesh = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1,3), process=False)
                    predicted = mesh_heights(mesh,xy[keep])
                record["historic_roof_comparison"] = stats(predicted,older)
                record["aligned_vertical_datum"] = offset is not None
        results.append(record)
    grouped = packets(results, [tile["id"] for tile in manifest["tiles"]])
    roofs = [r["historic_roof_comparison"] for r in results if r.get("historic_roof_comparison")]
    scored = [r for r in roofs if r["hit"]]
    summary = dict(place=str(place), sha256=digest, native=native, bounds_wsen=grid.bounds,
                   meters_per_stud=manifest["meters_per_stud"], tiles=len(manifest["tiles"]),
                   buildings=len(rows), audit_packets=len(grouped),
                   buildings_with_shell_nodes=sum(bool(r["native_shell_nodes"]) for r in results),
                   building_records_with_shells_after_aliases=sum(
                       bool(r["native_shell_nodes_after_aliases"]) for r in results
                   ),
                   buildings_with_procedural_modules=sum(bool(r["procedural_modules"]) for r in results),
                   buildings_with_prior_independent_facade_faces=sum(bool(r["historical_independent_facade_faces"]) for r in results),
                   eligible_roof_probes=sum(r["eligible"] for r in roofs), matched_roof_probes=sum(r["hit"] for r in roofs),
                   median_building_roof_mae_m=float(np.median([r["mae_m"] for r in scored])) if scored else None,
                   historic_roof_protocol="One metre interior points compared to historic airborne survey, screened by current airborne support and mapped vegetation.",
                   paving=dict(receipt["paving"]), building_records=results, packets=grouped)
    write_json(output,summary)
    print(f"{len(rows)} building records, {len(grouped)} packets, {summary['matched_roof_probes']:,} native roof hits",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    parser.add_argument("--inventory",type=Path,default=Path("build/berkeley-release-replay"))
    parser.add_argument("--replacements",type=Path,help="JSON mapping native specialist node names to original OSM IDs")
    args = parser.parse_args()
    audit(args.build,args.cache,args.inventory,read(args.replacements) if args.replacements else {},args.output)
