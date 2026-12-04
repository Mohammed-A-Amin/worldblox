"""Separate the parallel service road and footway at Donner Laboratory."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import runpy
from unittest.mock import patch

import numpy as np
import shapely
import trimesh

from worldblox import mapdata
from worldblox.export import add_local, scenery_groups, store_glb, write_json
from worldblox.grid import Grid
from worldblox.survey import prepare_survey
from worldblox.verify import verify

HERE = Path(__file__).resolve().parent
DONNER_FOOTWAY = "w908588755"
HAVILAND_ROAD = "w25079311"
PAVING = re.compile(r"r\d+_c\d+_(?:asphalt|concrete)_\d+")


def repartition(scenery):
    """Keep clear strips along both mapped centerlines and preserve the paved union."""
    path, = (f for f in scenery.features if f.id == DONNER_FOOTWAY)
    road, = (f for f in scenery.features if f.id == HAVILAND_ROAD)
    if (
        path.tags != {"highway": "footway"}
        or road.tags.get("highway") != "service"
        or "width" in road.tags
        or path.material != "concrete"
        or road.material != "asphalt"
        or any(f.kind != "road" or f.deck_plane is not None or f.id in scenery.deck_surfaces
               or f.id in scenery.bridge_approaches or f.tags.get("layer", "0") != "0"
               or any(f.tags.get(k, "no") != "no" for k in ("bridge", "tunnel", "covered", "area", "ford"))
               for f in (path, road))
    ):
        raise ValueError("Donner pavement source tags differ from the audited case")
    path_paving = mapdata._footway_service_surface(path, scenery, path.geometry)
    road_paving = mapdata._service_junction_surface(road, scenery, road.geometry)
    overlap = road_paving.intersection(path_paving)
    protected_path = path.centerline.buffer(0.65)
    protected_road = road.centerline.buffer(0.50)
    if not 20 < overlap.area < 29 or protected_path.intersects(protected_road):
        raise ValueError("Footprint and centerline measurements differ from the audited Donner site")
    path_owned = overlap.intersection(protected_path)
    road_owned = overlap.difference(path_owned)
    new_path = path_paving.difference(road_owned)
    new_road = road_paving.difference(path_owned)
    if (
        new_path.intersection(new_road).area > 1e-7
        or new_path.union(new_road).symmetric_difference(path_paving.union(road_paving)).area > 1e-7
        or new_path.symmetric_difference(path_paving).intersection(protected_path).area > 1e-7
        or new_road.symmetric_difference(road_paving).intersection(protected_road).area > 1e-7
    ):
        raise ValueError("The revised strips changed coverage or narrowed a protected corridor")
    # Change only the shared footprint. Leave the ordinary endpoint rules in charge
    # of the rest of each source geometry, including joins outside the audited tile.
    shapes = {path.id: path.geometry.difference(road_owned), road.id: road.geometry.difference(path_owned)}
    features = [replace(f, geometry=shapes[f.id]) if f.id in shapes else f for f in scenery.features]
    return replace(scenery, features=features, index=shapely.STRtree([f.geometry for f in features])), overlap


def combine_pavement(prior, latest, target, include):
    """Copy the selected pavement nodes from the newer assembly into an existing GLB."""
    glb = runpy.run_path(str(HERE / "south-hall/place_in_campus.py"))
    original, newer = [glb["read_glb"](path) for path in (prior, latest)]
    tree = {**{k: original[0][k] for k in ("asset", "scene")}, "scenes": [{"nodes": []}], "nodes": []}
    binary = bytearray()
    glb["copy_scene"](original, tree, binary, lambda node: not include(node["name"]), None)
    glb["copy_scene"](newer, tree, binary, lambda node: include(node["name"]), None)
    tree["scenes"][0]["nodes"] = list(range(len(tree["nodes"])))
    binary.extend(b"\0" * (-len(binary) % 4))
    tree["buffers"] = [{"byteLength": len(binary)}]
    data = glb["wire_glb"](tree, binary)
    target.write_bytes(data)
    return glb["sha"](data), tree


def rebuild(base, output, cache, composite=None):
    manifest = json.loads((base / "manifest.json").read_text())
    sources = json.loads((base / "sources.json").read_text())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    with patch.object(mapdata, "urlopen", side_effect=RuntimeError("Missing frozen OSM")), patch(
        "urllib.request.urlopen", side_effect=RuntimeError("Missing frozen survey")
    ):
        _, scenery, evidence = mapdata.load_map(grid, cache / "osm")
        survey = prepare_survey(grid, cache / "worldblox", source="alameda")
    if evidence["responses_sha256"] != sources["map"]["responses_sha256"] or survey.provenance != sources["survey"]:
        raise ValueError("The replay needs the exact OSM and survey observations")
    new_scenery, overlap = repartition(scenery)
    sample_region = overlap.buffer(.25)
    tile, = (tile for tile in grid.tiles() if tile.polygon.covers(sample_region))
    reports = {t["id"]: t for t in manifest["tiles"]}
    row = reports[tile.key]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    tile_origin = origin + np.asarray(row["translation_in_assembled_m"])
    heights = np.load(base / "terrain" / (tile.key + ".npy"))
    local, assembled = trimesh.Scene(), trimesh.Scene()
    for i, (material, mesh) in enumerate(scenery_groups(
        mapdata.build_scenery(new_scenery, tile.polygon, survey, heights)
    )):
        if material in ("asphalt", "concrete"):
            add_local(local, assembled, mesh, f"{tile.key}_{material}_{i}", tile_origin, origin)
    output.mkdir()
    (output / "tiles").mkdir()
    (output / "terrain").symlink_to((base / "terrain").resolve(), target_is_directory=True)
    for name in ("scale-28m.glb", "place_tiles.luau", "sources.json"):
        os.link(base / name, output / name)
    for t in manifest["tiles"]:
        if t != row:
            os.link(base / t["glb"], output / t["glb"])

    def include(name):
        return name.startswith(tile.key) and PAVING.fullmatch(name) and not name.endswith(("_9998", "_9999"))

    for path, candidate in ((row["glb"], local), (manifest["assembly"], assembled)):
        intermediate = output / ".paving.glb"
        store_glb(candidate, intermediate)
        fingerprint, tree = combine_pavement(base / path, intermediate, output / path, include)
        intermediate.unlink()
        if path == row["glb"]:
            row.update(sha256=fingerprint, meshes=len(tree["nodes"]), triangles=sum(
                tree["accessors"][p["indices"]]["count"] // 3
                for m in tree["meshes"] for p in m["primitives"]
            ))
        else:
            manifest.update(assembly_sha256=fingerprint, assembly_bytes=(output / path).stat().st_size)
    write_json(output / "manifest.json", manifest)
    result = verify(output)
    if result["meshes_with_topology_defects"]:
        raise ValueError("Pavement did not export as closed geometry")

    measure = runpy.run_path(str(HERE.parent / "transfer/path-junctions/grade_service_vertex_replay.py"))["pavement_depths"]
    x0, z0, x1, z1 = sample_region.bounds
    x, z = np.meshgrid(np.arange(x0, x1, .05), np.arange(z0, z1, .05))
    xy = np.column_stack((x.ravel(), z.ravel()))
    xy = xy[shapely.intersects_xy(sample_region, *xy.T)]
    values = []
    for directory in (base, output):
        local = measure(trimesh.load_scene(directory / row["glb"], process=False), tile.key, tile_origin, xy)
        full = measure(trimesh.load_scene(directory / manifest["assembly"], process=False), tile.key, origin, xy)
        np.testing.assert_allclose(local[0], full[0], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(local[2], full[2])
        values.append(full)
    (before, _, duplicate_before), (after, _, duplicate_after) = values
    paired = np.isfinite(before) & np.isfinite(after)
    grade = {
        "tile": tile.key, "ways": [DONNER_FOOTWAY, HAVILAND_ROAD],
        "overlap_footprint_m2": overlap.area, "samples": len(xy),
        "sample_spacing_m": .05, "close_before": int(duplicate_before.sum()), "close_after": int(duplicate_after.sum()),
        "new_close": int((duplicate_after & ~duplicate_before).sum()),
        "coverage_changes": int((np.isfinite(before) != np.isfinite(after)).sum()),
        "paired_top_heights_max_change_m": float(np.max(abs(before[paired] - after[paired]))),
        "boundary_basis": "Mapped route centerlines and 2022 aerial imagery. The split under canopy is inferred.",
    }
    if grade["coverage_changes"] or grade["new_close"] or grade["paired_top_heights_max_change_m"] > .001:
        raise ValueError("The new pavement changed tested coverage or surface heights")

    if composite is not None:
        # The combined landmark copy can predate the latest pavement patches.
        # Use the verified tile assembly for every asphalt and concrete node.
        path = output / "campus-with-south-hall.glb"
        assembly = output / manifest["assembly"]
        digest, _ = combine_pavement(composite, assembly, path, PAVING.fullmatch)
        helpers = runpy.run_path(str(HERE / "south-hall/place_in_campus.py"))
        read = helpers["read_glb"]
        signatures = helpers["scene_signatures"]
        old, donor, new = [signatures(read(p)) for p in (composite, assembly, path)]
        expected = {n: v for n, v in old.items() if not PAVING.fullmatch(n)}
        expected.update((n, v) for n, v in donor.items() if PAVING.fullmatch(n))
        if new.keys() != expected.keys():
            raise ValueError("Combined output differs from intended scene")
        for name, (mesh, transform) in expected.items():
            if new[name][0] != mesh or not np.array_equal(new[name][1], transform):
                raise ValueError(f"Unexpected asset or placement change: {name}")
        grade["combined_sha256"] = digest
        grade["combined_mesh_count"] = len(new)
        grade["unchanged_non_pavement_meshes"] = sum(not PAVING.fullmatch(n) for n in new)
    write_json(output / "parallel-paving-receipt.json", grade)
    print(json.dumps(grade, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--composite", type=Path, help="Also update a combined landmark GLB")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    rebuild(args.base, args.output, args.cache, args.composite)
