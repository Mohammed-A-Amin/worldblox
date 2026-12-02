"""Blind geographic transfer of the Berkeley native roof selectors to raw Oakland LiDAR."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from research.berkeley.roofer.campus import convert
from research.berkeley.roofer.campus_grade import choose, grade_one, summarize
from research.berkeley.roofer.learn import predict, predictors, score
from research.berkeley.roofer.run import VERSION, run_native, write_inputs
from worldblox.campus_building_grade import (
    _world_mesh,
    feature_nodes,
    independent_roof_grade,
)
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import Survey, _cached_scan, _photograph

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1] / "berkeley/roofer/learning.json"
PRIMARY = "CA_AlamedaCo_2_2021"
REFERENCE = "ARRA-CA_SanFranCoast_2010"
ASSEMBLY_HASH = "139b43af971b4eb69455e7a33c2a17260e6313e17bc9d6d4026fc3632300ccf6"
SOURCES_HASH = "ccde02e689a4a132af40060dbdc3c4ad3daf939b494b40a0edd444d5b43d598f"
BINARY_HASH = "21779cb679107b2c38b8b6bd67a582b5cd11b173bc6cbb81e19a3fda3c845514"
PARAMS_HASH = "c940fa2a066944867b613287725ff307caf7e9ee5a737c80c2a6a0d8d925ba96"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected source bytes: {path}")
    return path


def verify_scan(source, expected):
    fingerprint = hashlib.sha256(
        json.dumps(source["raw_sha256"], sort_keys=True).encode()
    ).hexdigest()
    if (
        fingerprint != expected["snapshot_manifest_sha256"]
        or source["raster_sha256"] != expected["raster_sha256"]
    ):
        raise ValueError(f"Source snapshot mismatch for {source['dataset']}")


def stage_native_inputs(cache, output, scan):
    # The frozen Berkeley helper hard-codes one cache entry name. Populate only
    # that local reader slot with verified Oakland bytes, to replay identical preprocessing.
    adapter = output / "native-input-adapter"
    slot = adapter / "worldblox/survey/raw/CA_AlamedaCo_3_2021"
    for key, sha in scan["raw_sha256"].items():
        source = verified(cache / "worldblox/survey/raw" / PRIMARY / key, sha)
        target = slot / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source.resolve())
    return adapter


def load_inputs(region, cache, evaluation=False):
    manifest = read(region / "manifest.json")
    sources = read(verified(region / "sources.json", SOURCES_HASH))
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    raw_cache = cache / "worldblox/survey"
    ground, heights, primary = _cached_scan(grid, raw_cache, PRIMARY)
    verify_scan(primary, sources["survey"]["primary_lidar"])
    if evaluation:
        older_ground, older_heights, older = _cached_scan(grid, raw_cache, REFERENCE)
        verify_scan(older, sources["survey"]["evaluation_only_lidar"])
    else:
        older_ground = older_heights = np.full_like(ground, np.nan)
    bands, affine, imagery = _photograph(grid, raw_cache)
    if imagery["sha256"] != sources["survey"]["naip"]["sha256"]:
        raise ValueError("Construction imagery mismatch")
    survey = Survey(
        grid, ground, heights, older_ground, older_heights, bands, affine, {}
    )
    shapes, _, osm = load_map(grid, cache / "osm")
    if osm["responses_sha256"] != sources["map"]["responses_sha256"]:
        raise ValueError("The OSM snapshot changed")
    clip = {k: p.intersection(grid.polygon) for k, p, _ in shapes}
    source = trimesh.load(
        verified(region / manifest["assembly"], ASSEMBLY_HASH),
        force="scene",
        process=False,
        skip_materials=True,
    )
    nodes = feature_nodes(source, manifest["features"], placement=None)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    cases = [
        (f, clip[f["id"]], _world_mesh(source, nodes[f["id"]], origin))
        for f in sorted(manifest["features"], key=lambda f: f["id"])
    ]
    return grid, survey, primary, origin, cases, sources


def load_candidate(output, ident, data, origin):
    if data["status"] != "exported" or data["triangles"] > MAX_TRIANGLES:
        return None
    path = verified(output / "models" / (ident + ".glb"), data["sha256"])
    m = trimesh.load(path, force="mesh", process=False)
    if len(m.faces) != data["triangles"] or not np.isfinite(m.vertices).all():
        raise ValueError(f"Serialized triangles differ in {ident}")
    m.apply_translation(origin)
    return m


def construct(output, cache, region, binary):
    start = perf_counter()
    binary = verified(binary.resolve(), BINARY_HASH)
    env = os.environ.copy()
    for lib in ("gdal", "proj"):
        env[lib.upper() + "_DATA"] = str(binary.parent.parent / "share" / lib)
    if (
        subprocess.check_output([binary, "--version"], text=True, env=env).strip()
        != VERSION
    ):
        raise ValueError("Unexpected native Roofer release")
    parameters = read(verified(TRAIN, PARAMS_HASH))["frozen_eight"]
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    models.mkdir()
    grid, survey, primary, origin, cases, sources = load_inputs(region, cache)
    adapter = stage_native_inputs(cache, output, primary)
    records = []
    for f, poly, base in cases:
        start_case = perf_counter()
        ident = f["id"]
        folder = output / ident
        folder.mkdir()
        native_start = None
        count = {}
        try:
            count = write_inputs(folder, grid, poly, survey, adapter, feature_id=ident)
            native_start = perf_counter()
            transform, feature = run_native(binary, folder, "proxy", env)
            candidate = convert(
                ident, feature, transform, grid, origin.tolist(), models
            )
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as err:
            candidate = {"status": "native_failed", "reason": str(err)}
        fit_seconds = perf_counter() - native_start if native_start is not None else 0
        native = load_candidate(output, ident, candidate, origin)
        route = choose(base, native, poly, survey)
        old = len(base.faces)
        new = len(native.faces) if native is not None else old
        triangles = {
            "worldblox": old,
            "native_with_fallback": new,
            "selector": new if route["route"] == "use_native" else old,
        }
        x = predictors({**route, "triangles": triangles}, candidate)
        prediction = predict(parameters, x) if x is not None else None
        records.append(
            {
                "id": ident,
                "clipped": f["clipped_at_selection"],
                "original_method": [p["roof_method"] for p in f["pieces"]],
                "input": count,
                "native": candidate,
                **route,
                "triangles": triangles,
                "ridge_x": x,
                "ridge_gain_m": prediction,
                "ridge_use_native": prediction is not None and prediction > 0.05,
                "native_seconds_including_solid_export": fit_seconds,
                "wall_seconds": perf_counter() - start_case,
            }
        )
        print(ident, candidate["status"], route["route"], flush=True)
    write_json(
        output / "frozen.json",
        {
            "protocol_sha256": digest(HERE / "protocol.md"),
            "baseline_sha256": ASSEMBLY_HASH,
            "sources_sha256": SOURCES_HASH,
            "binary": VERSION,
            "binary_sha256": BINARY_HASH,
            "learned_checkpoint_sha256": PARAMS_HASH,
            "source_snapshots": sources["survey"],
            "source_map": sources["map"]["responses_sha256"],
            "records": records,
            "wall_seconds": perf_counter() - start,
        },
    )


def evaluate(output, cache, region):
    frozen = read(output / "frozen.json")
    by_id = {r["id"]: r for r in frozen["records"]}
    _, survey, _, origin, cases, _ = load_inputs(region, cache, evaluation=True)
    rows = []
    for f, poly, base in cases:
        ident = f["id"]
        r = by_id[ident]
        native = load_candidate(output, ident, r["native"], origin)
        reference = independent_roof_grade(base, poly, survey)
        paired = grade_one(base, native, poly, survey, reference, r)
        quality = {
            k: v
            for k, v in reference.items()
            if k
            in {
                "status",
                "datum_ground_pairs",
                "ground_search_radius_m",
                "ground_mad_m",
                "older_minus_primary_ground_m",
                "lattice_spacing_m",
            }
        }
        rows.append({**r, "registration": quality, **paired})

    def summary(group):
        simple = summarize(group)
        sets = {
            "worldblox": set(),
            "all_valid_native": {
                r["id"]
                for r in group
                if r["native"]["status"] == "exported"
                and r["native"]["triangles"] <= MAX_TRIANGLES
            },
            "construction_gate": {r["id"] for r in group if r["route"] == "use_native"},
            "frozen_berkeley_ridge": {r["id"] for r in group if r["ridge_use_native"]},
        }
        simple["strategies"] = {name: score(group, ids) for name, ids in sets.items()}
        return simple

    return {
        "frozen_decisions_sha256": digest(output / "frozen.json"),
        "protocol_sha256": frozen["protocol_sha256"],
        "baseline_sha256": ASSEMBLY_HASH,
        "source_snapshots": frozen["source_snapshots"],
        "source_map": frozen["source_map"],
        "binary": frozen["binary"],
        "binary_sha256": BINARY_HASH,
        "learned_checkpoint_sha256": PARAMS_HASH,
        "construction_wall_seconds": frozen["wall_seconds"],
        "native_wall_seconds_including_solid_export": sum(
            r["native_seconds_including_solid_export"] for r in rows
        ),
        "groups": {
            k: summary(g)
            for k, g in (
                ("all", rows),
                ("full_footprint", [r for r in rows if not r["clipped"]]),
                ("clipped", [r for r in rows if r["clipped"]]),
            )
        },
        "records": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["construct", "grade"])
    p.add_argument(
        "--region",
        type=Path,
        default=Path("build/circulation-refinement/oakland-rigid-transfer/original"),
    )
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--binary", type=Path, default=Path("/tmp/worldblox-roofer-1.0.0/bin/roofer")
    )
    a = p.parse_args()
    if a.phase == "construct":
        construct(a.output, a.cache, a.region, a.binary)
    else:
        result = evaluate(a.output, a.cache, a.region)
        write_json(a.report or a.output / "evaluation.json", result)
        print(json.dumps(result["groups"]["all"]["strategies"], indent=2))
