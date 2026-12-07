"""Compare WorldCover with East Bay mapped pavement on a fixed Berkeley block."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import fiona
import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import shapely
import trimesh

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.export import write_json
from worldblox.global_survey import prepare_global_survey
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.verify import verify


BOUNDS = (-122.26010, 37.86978, -122.25860, 37.87099)
GEODATABASE = "AlamedaContraCosta_Impervious_13April2023.gdb"
PAVED_COLORS = {"Paved Road": (111, 108, 105), "Other Paved Surface": (170, 158, 145)}
URBAN_GROUND = (128, 138, 106)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_paving(grid, archive):
    with fiona.open(f"zip://{archive.resolve()}!{GEODATABASE}") as collection:
        to_source = Transformer.from_crs(4326, collection.crs, always_xy=True)
        to_wgs = Transformer.from_crs(collection.crs, 4326, always_xy=True)
        query = to_source.transform_bounds(*grid.bounds)
        grouped = {kind: [] for kind in PAVED_COLORS}
        source_counts = Counter()
        for feature in collection.filter(bbox=query):
            kind = feature.properties["Class"]
            source_counts[kind] += 1
            if kind in grouped:
                geometry = shapely.make_valid(shapely.geometry.shape(feature.geometry))
                geometry = shapely.transform(geometry, to_wgs.transform, interleaved=False)
                geometry = shapely.transform(geometry, grid.project, interleaved=False)
                grouped[kind].append(geometry.intersection(grid.polygon))
    return {kind: shapely.union_all(parts) for kind, parts in grouped.items()}, source_counts


class LocalGroundColors:
    def __init__(self, survey, paving, archive):
        self.survey = survey
        self.paving = paving
        self.provenance = {
            **survey.provenance,
            "local_ground_colors": {
                "source": "Alameda and Contra Costa Impervious Surfaces (2020)",
                "item": "https://www.arcgis.com/home/item.html?id=f81d054c0f8e451c8bf66844b87c8f28",
                "archive_sha256": sha256(archive),
                "fallback": "Neutral ground swatch outside mapped paving in WorldCover built-up cells",
            },
        }

    def __getattr__(self, name):
        return getattr(self.survey, name)

    def color(self, x, z):
        rgb = self.survey.color(x, z).copy()
        rgb[self.survey.landcover(x, z) == 50] = URBAN_GROUND
        for kind, color in PAVED_COLORS.items():
            rgb[shapely.intersects_xy(self.paving[kind], x, z)] = color
        return rgb


def compare_exports(before, after, output):
    def compare_pair(a_path, b_path):
        a = trimesh.load(a_path, force="scene", process=False)
        b = trimesh.load(b_path, force="scene", process=False)
        assert set(a.graph.nodes_geometry) == set(b.graph.nodes_geometry)
        textures = {}
        for name in a.graph.nodes_geometry:
            at, ag = a.graph[name]
            bt, bg = b.graph[name]
            am, bm = a.geometry[ag], b.geometry[bg]
            for left, right in ((at, bt), (am.vertices, bm.vertices), (am.faces, bm.faces)):
                np.testing.assert_array_equal(left, right)
            if name.endswith("_ground"):
                textures[name] = tuple(
                    np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
                    for mesh in (am, bm)
                )
        return textures

    textures = compare_pair(before / "campus.glb", after / "campus.glb")
    tile = "r00_c00"
    a, b = textures[f"{tile}_ground"]
    tile_pair = compare_pair(before / "tiles" / f"{tile}.glb", after / "tiles" / f"{tile}.glb")
    np.testing.assert_array_equal(tile_pair[f"{tile}_ground"], (a, b))
    for label, pixels in (("worldcover", a), ("east-bay", b)):
        Image.fromarray(pixels).save(output / f"{label}-terrain.png")
    return {
        "texture_pixels_w_h": list(a.shape[1::-1]),
        "changed_texture_pixels": int(np.count_nonzero(np.any(a != b, axis=2))),
        "geometry_identical_in_tile_and_assembly": True,
    }


def read_canopy(grid, tif, output):
    width, height = round(grid.width), round(grid.height)
    canopy = np.full((height, width), 255, dtype=np.uint8)
    with rasterio.open(tif) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=canopy,
            dst_transform=from_bounds(*grid.bounds, width, height),
            dst_crs="EPSG:4326",
            dst_nodata=255,
            resampling=Resampling.nearest,
        )
        source_resolution = list(src.res)
    Image.fromarray(canopy).save(output / "canopy-classes.png")
    return {
        "source": "https://www.arcgis.com/home/item.html?id=61210c5ef62441219712b581ade63dc2",
        "source_pixel_spacing_m": source_resolution,
        "tree_canopy_cells": int(np.count_nonzero(canopy == 1)),
        "covered_cells": int(np.count_nonzero(canopy != 255)),
        "applied_to_model": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    output, cache = args.output, args.cache
    archive = cache / "east-bay-landcover" / "impervious.zip"
    canopy = cache / "east-bay-landcover" / "ALCC_UNIFIED_CANCOV_1M.tif"
    grid = Grid(BOUNDS)
    survey = prepare_global_survey(grid, cache / "worldblox")
    features, scenery, map_source = load_map(grid, cache / "osm", building_passages=True)
    paving, source_counts = read_paving(grid, archive)
    before, after = output / "before", output / "after"
    if not (before / "manifest.json").exists():
        compile_region(
            grid, survey, features, scenery, map_source, before, DEFAULT_POLICY,
            registered_facades=False,
        )
    if after.exists():
        parser.error("Use a fresh output directory for the candidate")
    compile_region(
        grid, LocalGroundColors(survey, paving, archive), features, scenery, map_source,
        after, DEFAULT_POLICY, registered_facades=False,
    )
    receipt = {
        "bounds_wsen": list(BOUNDS),
        "mapped_pavement_area_m2": round(shapely.union_all(list(paving.values())).area, 2),
        "study_area_m2": round(grid.polygon.area, 2),
        "source_polygons_intersecting_query_by_class": source_counts,
        "canopy": read_canopy(grid, canopy, output),
        "exports": compare_exports(before, after, output),
        "verification": {"before": verify(before), "after": verify(after)},
    }
    write_json(output / "comparison.json", receipt)


if __name__ == "__main__":
    main()
