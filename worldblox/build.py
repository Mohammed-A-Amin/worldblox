"""Compile a regional scene and a set of independently inspectable Roblox import tiles."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import shapely
import trimesh

from .appearance import RoofAtlas
from .buildings import DEFAULT_POLICY, build_building
from .export import add_local, individual_meshes, scenery_groups, store_glb, write_json
from .policy import read_program
from .facades import apply_facade
from .groundcover import apply_groundcover
from .grid import BERKELEY, METERS_PER_STUD, Grid
from .mapdata import build_scenery, load_map
from .studio import write_helpers
from .survey import prepare_survey
from .terrain import terrain_mesh


def load_policy(path):
    if path is None:
        return DEFAULT_POLICY
    return read_program(json.loads(Path(path).read_text()))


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


def compile_region(grid, survey, features, scenery, map_source, output, policy):
    output.mkdir(parents=True, exist_ok=True)
    tiles_dir = output / "tiles"
    tiles_dir.mkdir(exist_ok=True)
    heights_dir = output / "terrain"
    heights_dir.mkdir(exist_ok=True)
    groups = place_features(features, grid)
    # Monitor absolute height in the manifest, keep Roblox and GLB heights near the origin.
    za, xa = np.mgrid[0 : grid.height : 20, 0 : grid.width : 20]
    datum = float(np.floor(np.nanmin(survey.ground(xa, za))))
    center = np.array([grid.width / 2, datum, grid.height / 2])
    assembled = trimesh.Scene()
    tile_reports, feature_reports = [], []
    roof_methods = Counter()
    for tile in grid.tiles():
        local = trimesh.Scene()
        x, z, e, s = tile.bounds
        origin = np.array([x, datum, z])

        def add(mesh, name):
            add_local(local, assembled, mesh, tile.key + "_" + name, origin, center)

        terrain, heights = terrain_mesh(tile, survey)
        add(terrain, "ground")
        np.save(heights_dir / (tile.key + ".npy"), heights, allow_pickle=False)
        pending = []
        roof_meshes = []
        for fid, polygons, tags, clipped in groups[tile.row, tile.col]:
            piece_stats = []
            for k, poly in enumerate(polygons):
                pieces, meta = build_building(poly, tags, survey, policy)
                if not clipped:
                    pieces, meta = apply_facade(fid, grid, survey, pieces, meta)
                if "naip" in survey.provenance:
                    meta["roof_color"] = (
                        "projected NAIP RGB, including shadows and occlusions"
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
            scenery_groups(build_scenery(scenery, tile.polygon, survey))
        ):
            add(
                apply_groundcover(mesh, tile, terrain, material, survey),
                f"{material}_{i}",
            )
        filename = tile.key + ".glb"
        digest = store_glb(local, tiles_dir / filename)
        tile_reports.append(
            {
                "id": tile.key,
                "bounds_east_south_m": list(tile.bounds),
                "glb": "tiles/" + filename,
                "sha256": digest,
                "translation_in_assembled_m": (origin - center).tolist(),
                "ground_posts": list(heights.shape),
                "meshes": len(local.geometry),
                "triangles": sum(len(m.faces) for m in local.geometry.values()),
            }
        )
        print(f"{tile.key}  {tile_reports[-1]['triangles']:,} triangles", flush=True)
    model = output / "campus.glb"
    digest = store_glb(assembled, model)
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
        "assembly": "campus.glb",
        "assembly_sha256": digest,
        "assembly_bytes": model.stat().st_size,
        "policy": asdict(policy),
        "tiles": tile_reports,
        "features": feature_reports,
    }
    write_json(output / "manifest.json", info)
    write_helpers(output, info)
    write_json(
        output / "sources.json", {"map": map_source, "survey": survey.provenance}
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
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("build/berkeley"))
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    grid = Grid(args.bounds)
    if args.output.exists():
        parser.error(
            f"Existing output {args.output}; provide a fresh output directory for this build."
        )
    survey = prepare_survey(grid, args.cache / "worldblox")
    features, scenery, src = load_map(grid, args.cache / "osm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix=".worldblox-"
    ) as tmp:
        stage = Path(tmp) / "scene"
        info = compile_region(
            grid, survey, features, scenery, src, stage, load_policy(args.policy)
        )
        stage.rename(args.output)
    print(f"{len(info['tiles'])} tiles -> {args.output}/campus.glb", flush=True)


if __name__ == "__main__":
    main()
