"""Compare native AHN5 classified-laser reconstruction and supplied Dutch roof geometry."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import laspy
import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon, mapping

from research.transfer.rotterdam.roof_transfer import read_surface
from worldblox.cityjson_buildings import convert
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.terrain_fit import raster_centers

HERE = Path(__file__).resolve().parent
TILE = "https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.LAZ"
TILE_HASH = "3e13108085e9f38c76fbfee6341e4d9edbeaad323f9869a749153f7a6daa0106"
BINARY_HASH = "21779cb679107b2c38b8b6bd67a582b5cd11b173bc6cbb81e19a3fda3c845514"
RECEIPT = HERE.parent / "rotterdam/roof-transfer.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"File differs from source receipt: {path}")
    return path


def sources(region):
    region_receipt = region / "source-receipt.json"
    hashes = read(region_receipt if region_receipt.exists() else RECEIPT)
    manifest = read(region / "buildings.json")
    doc = read(
        verify(region / "rotterdam.json", hashes["recorded_3dbag_source_sha256"])
    )
    tr = doc["metadata"]["transform"]
    rows = {}
    for feature in doc["features"]:
        ident = feature["id"]
        parent = feature["CityObjects"][ident]
        attrs = parent["attributes"]
        xyz = np.asarray(feature["vertices"]) * tr["scale"] + tr["translate"]
        plans = [
            g
            for g in parent["geometry"]
            if str(g["lod"]) == "0" and g["type"] == "MultiSurface"
        ]
        (p,) = plans
        poly = shapely.union_all(
            [
                Polygon(xyz[rings[0], :2], [xyz[r, :2] for r in rings[1:]])
                for rings in p["boundaries"]
            ]
        )
        if not poly.is_valid or poly.is_empty:
            raise ValueError(f"Invalid footprint {ident}")
        rows[ident] = {
            "footprint": poly,
            "source": attrs["b3_pw_bron"],
            "year": attrs["b3_pw_datum"],
        }
    return manifest, rows, hashes


def crop(cloud_path, target, poly):
    xmin, ymin, xmax, ymax = poly.buffer(10).bounds
    classes = Counter()
    count = 0
    gps_min, gps_max = float("inf"), float("-inf")
    with laspy.open(verify(cloud_path, TILE_HASH)) as reader:
        if reader.header.parse_crs().to_epsg() != 7415:
            raise ValueError("Expected RD New + NAP height")
        with laspy.open(target, mode="w", header=reader.header) as writer:
            for pts in reader.chunk_iterator(500_000):
                keep = (
                    (pts.x >= xmin)
                    & (pts.x <= xmax)
                    & (pts.y >= ymin)
                    & (pts.y <= ymax)
                    & ~np.asarray(pts.withheld, dtype=bool)
                )
                if not keep.any():
                    continue
                selected = pts[keep]
                count += len(selected)
                ids, ns = np.unique(selected.classification, return_counts=True)
                classes.update(dict(zip(map(int, ids), map(int, ns))))
                gps_min = min(gps_min, float(selected.gps_time.min()))
                gps_max = max(gps_max, float(selected.gps_time.max()))
                writer.write_points(selected)
    if not classes[2] or not classes[6]:
        raise ValueError(
            "Native input lacks classified building or ground observations"
        )
    return {
        "input_url": TILE,
        "input_sha256": TILE_HASH,
        "crop_sha256": sha(target),
        "bounds": [xmin, ymin, xmax, ymax],
        "total": count,
        "classes": dict(classes),
        "raw_gps_time_range": [gps_min, gps_max],
    }


def make_native(output, cloud, region, binary):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    manifest, rows, hashes = sources(region)
    geo = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::28992"}},
        "features": [
            {
                "type": "Feature",
                "properties": {"bag": k},
                "geometry": mapping(v["footprint"]),
            }
            for k, v in rows.items()
        ],
    }
    write_json(output / "footprints.geojson", geo)
    observations = crop(
        cloud,
        output / "classified.laz",
        shapely.union_all([v["footprint"] for v in rows.values()]),
    )
    binary = verify(binary.resolve(), BINARY_HASH)
    env = os.environ.copy()
    for lib in ["gdal", "proj"]:
        env[lib.upper() + "_DATA"] = str(binary.parent.parent / "share" / lib)
    command = [
        str(binary),
        "-j",
        "2",
        "--lod22",
        "--id-attribute",
        "bag",
        "--srs",
        "EPSG:7415",
        "classified.laz",
        "footprints.geojson",
        "native",
    ]
    tick = perf_counter()
    with (output / "native.log").open("w") as stream:
        subprocess.run(
            command,
            cwd=output,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=180,
        )
    elapsed = perf_counter() - tick
    configs = {}
    for file in sorted((output / "native").glob("*.city.jsonl")):
        with file.open() as stream:
            header = json.loads(next(stream))
            for line in stream:
                if not line.strip():
                    continue
                feat = json.loads(line)
                k = feat["id"]
                if k in configs or k not in rows:
                    raise ValueError(f"Repeated or unexpected native parent {k}")
                cfg = {
                    "mode": feat["CityObjects"][k]
                    .get("attributes", {})
                    .get("rf_extrusion_mode")
                }
                try:
                    raw, receipt = convert(
                        {"metadata": header, "features": [feat]},
                        source_url=TILE,
                        credit="AHN / Het Waterschapshuis, TU Delft GeoTiles, 3DBAG",
                        credit_url="https://geotiles.citg.tudelft.nl/",
                        license_url="https://creativecommons.org/licenses/by/4.0/",
                    )
                    path = output / (k + ".glb")
                    path.write_bytes(raw)
                    mesh = trimesh.load(
                        path, force="mesh", process=False, skip_materials=True
                    )
                    mesh.merge_vertices(merge_tex=True, merge_norm=True)
                    if (
                        not mesh.is_volume
                        or not mesh.is_winding_consistent
                        or np.min(mesh.area_faces) <= 0
                    ):
                        raise ValueError(
                            "Native triangulated building is not a closed positive solid"
                        )
                    cfg.update(
                        status="exported",
                        triangles=len(mesh.faces),
                        sha256=sha(path),
                        min_area_m2=float(np.min(mesh.area_faces)),
                        nodes=receipt["nodes"],
                        origin=receipt["origin_native_east_north_up_m"],
                    )
                except ValueError as err:
                    cfg.update(status="rejected", reason=str(err))
                configs[k] = cfg
    for k in set(rows) - set(configs):
        configs[k] = {"status": "missing_native"}
    write_json(
        output / "run.json",
        {
            "binary_sha256": BINARY_HASH,
            "binary": subprocess.check_output(
                [binary, "--version"], env=env, text=True
            ).strip(),
            "time_solver_seconds": elapsed,
            "time_construction_seconds": perf_counter() - start,
            "protocol_sha256": hashes.get("protocol_sha256", sha(HERE / "protocol.md")),
            "source_models_sha256": hashes["recorded_3dbag_source_sha256"],
            "original_glb_sha256": manifest["sha256"],
            "raw": observations,
            "features": configs,
        },
    )
    print(Counter(v["status"] for v in configs.values()), flush=True)


def load_group(path, meta, origin_native):
    scene = trimesh.load(path, force="scene", process=False, skip_materials=True)
    by_parent = {}
    for item in meta:
        if item["kind"] != "RoofSurface":
            continue
        (parent,) = item["parents"]
        trans, key = scene.graph[item["node"]]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(trans)
        # Bring every source into the same local projected east/up/south frame.
        delta = np.asarray(origin_native)[[0, 2, 1]] * [1, 1, -1]
        mesh.apply_translation(delta)
        by_parent.setdefault(parent, []).append(mesh)
    return {k: trimesh.util.concatenate(v) for k, v in by_parent.items()}


def prepare_choices(region, output):
    manifest, rows, hashes = sources(region)
    run = read(output / "run.json")
    original = load_group(
        verify(region / "buildings.glb", hashes["source_glb_sha256"]),
        manifest["nodes"],
        manifest["origin_native_east_north_up_m"],
    )
    flat_path = verify(
        region / "roof-transfer/roofs-flat.glb", hashes["roofs_glb_sha256"]["flat"]
    )
    flat = load_group(
        flat_path, manifest["nodes"], manifest["origin_native_east_north_up_m"]
    )
    construction = verify(
        region / "ahn5-dsm.tif", hashes["source_surfaces_sha256"]["construction"]
    )
    inputs = {}
    for ident, r in sorted(rows.items()):
        cfg = run["features"][ident]
        if r["source"] != "ahn5":
            continue
        xz = raster_centers(r["footprint"].bounds, 0.5, (0.25, 0.25))
        xz = xz[shapely.contains_xy(r["footprint"].buffer(-1), *xz.T)]
        primary = read_surface(construction, xz) if len(xz) else np.array([])
        real = xz * [1, -1]
        native = original[ident]
        if cfg["status"] == "exported":
            native = load_group(
                verify(output / (ident + ".glb"), cfg["sha256"]),
                cfg["nodes"],
                cfg["origin"],
            )[ident]
        roof = {
            "supplied": original[ident],
            "flat": flat[ident],
            "native_with_fallback": native,
        }
        heights = {k: mesh_heights(g, real) for k, g in roof.items()}
        valid = np.isfinite(primary) & np.isfinite(heights["supplied"])
        paired = valid & np.isfinite(heights["native_with_fallback"])
        diff = (
            {
                k: float(np.quantile(abs(v[paired] - primary[paired]), 0.9))
                for k, v in heights.items()
            }
            if paired.any()
            else {}
        )
        use = bool(
            cfg["status"] == "exported"
            and paired.sum() >= 20
            and paired.sum() >= 0.98 * valid.sum()
            and diff["native_with_fallback"] + 0.05 < diff["supplied"]
        )
        heights["construction_gate"] = (
            heights["native_with_fallback"] if use else heights["supplied"]
        )
        row = {
            "id": ident,
            "source": r["source"],
            "supplier_acquisition_year": r["year"],
            "native_status": cfg["status"],
            "native_mode": cfg.get("mode"),
            "native_sha256": cfg.get("sha256"),
            "native_rejection": cfg.get("reason"),
            "roof_triangles": {k: len(g.faces) for k, g in roof.items()},
            "primary_supplied_hits": int(valid.sum()),
            "primary_pairs": int(paired.sum()),
            "primary_p90_m": diff,
            "use_native": use,
        }
        row["roof_triangles"]["construction_gate"] = row["roof_triangles"][
            "native_with_fallback" if use else "supplied"
        ]
        inputs[ident] = (row, xz, heights)
    return inputs, rows, hashes


def grade(region, output):
    inputs, rows, hashes = prepare_choices(region, output)
    # Freeze route choices to disk before opening the independently acquired DSM.
    write_json(output / "choices.json", [r for r, _, _ in inputs.values()])
    reference = verify(
        region / "ahn4-dsm.zip", hashes["source_surfaces_sha256"]["evaluation"]
    )
    # A single compact read avoids repeatedly inflating the same archived DSM.
    sites = np.concatenate([xz for _, xz, _ in inputs.values()])
    observed = read_surface(reference, sites) if len(sites) else np.array([])
    offset = 0
    records = []
    for r, xz, heights in inputs.values():
        truth = observed[offset : offset + len(xz)]
        offset += len(xz)
        obs = np.isfinite(truth)
        both = obs.copy()
        for h in heights.values():
            both &= np.isfinite(h)
        metrics = {}
        if both.sum() >= 20:
            for k, v in heights.items():
                diff = abs(v[both] - truth[both])
                metrics[k] = {
                    "p90": float(np.quantile(diff, 0.9)),
                    "median": float(np.median(diff)),
                }
        records.append(
            {
                **r,
                "reference_observations": int(obs.sum()),
                "paired": int(both.sum()),
                "hits": {
                    k: int((obs & np.isfinite(v)).sum()) for k, v in heights.items()
                },
                "errors_m": metrics,
            }
        )

    def summarize(sample):
        scored = [r for r in sample if r["errors_m"]]
        scores = {}
        for k in ("supplied", "flat", "native_with_fallback", "construction_gate"):
            err = np.array([r["errors_m"][k]["p90"] for r in scored])
            orig = np.array([r["errors_m"]["supplied"]["p90"] for r in scored])
            scores[k] = {
                "mean_parent_p90_m": float(err.mean()) if len(err) else None,
                "improved_over_5cm": int(np.sum(err + 0.05 < orig)),
                "worsened_over_5cm": int(np.sum(err > orig + 0.05)),
                "above_2m": int(np.sum(err > 2)),
                "roof_triangles": sum(r["roof_triangles"][k] for r in sample),
                "hits": sum(r["hits"][k] for r in sample),
            }
        return {
            "features": len(sample),
            "scored": len(scored),
            "common_sites": sum(r["paired"] for r in scored),
            "eligible_sites": sum(r["reference_observations"] for r in sample),
            "gate_chose_native": sum(r["use_native"] for r in sample),
            "methods": scores,
        }

    run = read(output / "run.json")
    return {
        "run": {k: v for k, v in run.items() if k != "features"},
        "construction_choices_sha256": sha(output / "choices.json"),
        "full_native_run_sha256": sha(output / "run.json"),
        "source_rasters": hashes["source_surfaces_sha256"],
        "acquisition_groups": dict(Counter(r["source"] for r in rows.values())),
        "excluded_supplied_acquisitions": [
            k for k, v in rows.items() if v["source"] != "ahn5"
        ],
        "all": summarize(records),
        "native_exportable_only": summarize(
            [r for r in records if r["native_status"] == "exported"]
        ),
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["construct", "grade"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--region", default=Path("build/rotterdam-cityjson"), type=Path)
    p.add_argument(
        "--cloud", default=Path("build/rotterdam-native-source/37HN1_06.LAZ"), type=Path
    )
    p.add_argument(
        "--binary", default=Path("/tmp/worldblox-roofer-1.0.0/bin/roofer"), type=Path
    )
    a = p.parse_args()
    if a.stage == "construct":
        make_native(a.output, a.cloud, a.region, a.binary)
    else:
        result = grade(a.region, a.output)
        write_json(a.report or a.output / "results.json", result)
        print(json.dumps(result["all"], indent=2))
