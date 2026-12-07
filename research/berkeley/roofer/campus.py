"""Reconstruct every mapped campus footprint with native Roofer or replay raw survey controls."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import laspy
import numpy as np
import shapely
from pyproj import CRS, Transformer

from research.berkeley.roofer.decimate import roof_returns
from research.berkeley.roofer.run import (
    UTM,
    VERSION,
    export_glb,
    roof_mesh,
    run_native,
    write_inputs,
)
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.roof_fit import roof_observation_mask, store_guide_arrays
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers

HERE = Path(__file__).resolve().parent


def reduced_inputs(folder, grid, footprints, survey, cache, decimate):
    utm = Transformer.from_crs(4326, UTM, always_xy=True)
    layers = [
        {
            "type": "Feature",
            "properties": {"osm_id": ident},
            "geometry": shapely.transform(
                poly, lambda x, z: utm.transform(*grid.lonlat(x, z)), interleaved=False
            ).__geo_interface__,
        }
        for ident, poly in footprints.items()
    ]
    write_json(
        folder / "footprints.geojson",
        {
            "type": "FeatureCollection",
            "name": "buildings",
            "crs": {
                "type": "name",
                "properties": {"name": "urn:ogc:def:crs:EPSG::32610"},
            },
            "features": layers,
        },
    )
    xy = raster_centers((-8, -8, grid.width + 8, grid.height + 8), 1, (0.5, 0.5))
    ground = survey.observed_ground(*xy.T)
    measured_ground = np.isfinite(ground)
    top = survey.surface(*xy.T)
    support = roof_observation_mask(survey, xy)
    if support is None:
        raise ValueError("Roofer requires a surface-observation screen")
    footprint = shapely.union_all(list(footprints.values()))
    shapely.prepare(footprint)
    roof = (
        shapely.contains_xy(footprint, *xy.T)
        & np.isfinite(top)
        & (top > survey.ground(*xy.T) + 2.5)
        & support
    )
    extra = {}
    roof_xy, heights = xy[roof], top[roof]
    if decimate:
        roof_xy, heights, extra = roof_returns(cache, grid, survey, footprint)
    points = np.vstack((xy[measured_ground], roof_xy))
    h = np.concatenate((ground[measured_ground], heights))
    x, y = utm.transform(*grid.lonlat(*points.T))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.add_crs(CRS.from_epsg(UTM))
    header.scales = [0.001] * 3
    header.offsets = np.floor([x.min(), y.min(), h.min()])
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = x, y, h
    cloud.classification = np.repeat(
        [2, 6], [measured_ground.sum(), len(heights)]
    ).astype("uint8")
    cloud.number_of_returns = cloud.return_number = np.ones(len(h), dtype="uint8")
    cloud.write(folder / "reduced.laz")
    return {
        "class_2_observed_ground_cells": int(measured_ground.sum()),
        "class_6_inferred_roof_cells": len(heights),
        **extra,
    }


def convert(ident, feature, transform, grid, origin, output, *, model_format="glb"):
    attrs = feature["CityObjects"][ident].get("attributes", {})
    data = {
        "mode": attrs.get("rf_extrusion_mode"),
        "primary_rmse_m": attrs.get("rf_rmse_lod22"),
        "primary_nodata_fraction": attrs.get("rf_nodata_frac"),
    }
    if not any(
        g.get("type") == "Solid" and str(g.get("lod")) == "2.2"
        for o in feature["CityObjects"].values()
        for g in o.get("geometry", [])
    ):
        return {**data, "status": "no_lod22_solid"}
    try:
        if model_format == "npz":
            mesh, _ = roof_mesh(feature, transform, grid, origin)
            result = {"triangles": len(mesh.faces),
                      "sha256": store_guide_arrays(output / (ident + ".npz"), mesh)}
        else:
            result = export_glb(
                output, feature, transform, grid, origin, stem=ident, node=ident
            )
    except ValueError as error:
        return {**data, "status": "unusable_solid", "reason": str(error)}
    return {
        **data,
        "status": "exported",
        "triangles": result["triangles"],
        "sha256": result["sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reduced", "decimated", "raw", "raw-campus"))
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--region", type=Path, default=Path("build/berkeley-fitted-terrain")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    env = os.environ.copy()
    for name in ("gdal", "proj"):
        env[name.upper() + "_DATA"] = str(binary.parent.parent / "share" / name)
    if (
        subprocess.check_output([binary, "--version"], env=env, text=True).strip()
        != VERSION
    ):
        raise ValueError(f"Expected {VERSION}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    start = perf_counter()
    grid = Grid()
    manifest = json.loads((args.region / "manifest.json").read_text())
    split = json.loads((HERE.parent / "split.json").read_text())
    buildings, _, osm = load_map(grid, args.cache / "osm")
    survey = prepare_survey(grid, args.cache / "worldblox")
    if {
        "map": osm["responses_sha256"],
        "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
    } != split["source_snapshot"]:
        raise ValueError("Pinned construction source changed")
    wanted = {f["id"] for f in manifest["features"]}
    polygons = {k: p.intersection(grid.polygon) for k, p, _ in buildings if k in wanted}
    if polygons.keys() != wanted:
        raise ValueError("Incomplete campus building inventory")
    origin = manifest["assembled_origin_east_up_south_m"]
    rows, counts = {}, {}
    if args.mode in {"reduced", "decimated"}:
        counts = reduced_inputs(
            output, grid, polygons, survey, args.cache, args.mode == "decimated"
        )
        solver_start = perf_counter()
        with (output / "native.log").open("w") as log:
            subprocess.run(
                [
                    binary,
                    "-j",
                    "4",
                    "--lod22",
                    "--id-attribute",
                    "osm_id",
                    "--srs",
                    "EPSG:32610",
                    "reduced.laz",
                    "footprints.geojson",
                    "native",
                ],
                cwd=output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
                check=True,
            )
        solver_seconds = perf_counter() - solver_start
        pieces = defaultdict(list)
        for path in sorted((output / "native").glob("*.city.jsonl")):
            with path.open() as stream:
                transform = json.loads(next(stream))["transform"]
                for line in stream:
                    if not line.strip():
                        continue
                    feature = json.loads(line)
                    ident = feature["id"]
                    if ident not in wanted:
                        raise ValueError(f"Unknown native ID {ident}")
                    pieces[ident].append((feature, transform))
        for ident, native in pieces.items():
            if len(native) > 1:
                # The native reader separates disconnected footprint components.
                # Preserve the full existing shell when it returned a partial reconstruction.
                modes = [
                    f["CityObjects"][ident]["attributes"]["rf_extrusion_mode"]
                    for f, _ in native
                ]
                rows[ident] = {
                    "status": "partial_native_multipart"
                    if "skip" in modes
                    else "unassembled_native_multipart",
                    "piece_modes": modes,
                }
            else:
                feature, transform = native[0]
                rows[ident] = convert(
                    ident, feature, transform, grid, origin, output / "models"
                )
        for ident in sorted(wanted - rows.keys()):
            rows[ident] = {"status": "absent_from_native_output"}
    else:
        solver_seconds = 0.0
        selected = (
            sorted(wanted)
            if args.mode == "raw-campus"
            else split["development"] + split["locked"]
        )
        for ident in selected:
            temp = output / ident
            temp.mkdir()
            count = write_inputs(
                temp, grid, polygons[ident], survey, args.cache, feature_id=ident
            )
            tick = perf_counter()
            try:
                tr, f = run_native(binary, temp, "proxy", env)
                row = convert(ident, f, tr, grid, origin, output / "models")
            except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
                row = {"status": "native_failed", "reason": str(error)}
            solver_seconds += perf_counter() - tick
            rows[ident] = {**row, "input": count}
            print(ident, row["status"], flush=True)
            write_json(output / "progress.json", rows)
    receipt = {
        "mode": args.mode,
        "binary": VERSION,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "construction_snapshot": split["source_snapshot"],
        "imagery_sha256": survey.provenance["naip"]["sha256"],
        "origin": origin,
        "inputs": counts,
        "state_counts": dict(Counter(r["status"] for r in rows.values())),
        "features": rows,
        "native_wall_seconds": solver_seconds,
        "total_wall_seconds": perf_counter() - start,
    }
    write_json(output / "run.json", receipt)
    print(receipt["state_counts"])


if __name__ == "__main__":
    main()
