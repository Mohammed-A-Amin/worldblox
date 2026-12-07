"""Fit Roofer candidates from map footprints and screened lidar cells alone."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from research.berkeley.roofer.campus import convert, reduced_inputs
from research.berkeley.roofer.run import VERSION, UTM
from roof_guides import recover_guides, native_pieces, recover_surface
from worldblox.export import write_json
from worldblox.grid import Grid


def prepare_roof_guides(output, grid, survey, features, source, cache, binary, *, model_format="npz"):
    binary = binary.resolve(strict=True)
    output = output.resolve()
    if "naip" in survey.provenance:
        raise ValueError("The campus Roofer pass requires the imagery-free lidar adapter")
    env = os.environ.copy()
    for key in ("gdal", "proj"):
        env[key.upper() + "_DATA"] = str(binary.parent.parent / "share" / key)
    if subprocess.check_output([binary, "--version"], env=env, text=True).strip() != VERSION:
        raise ValueError(f"Expected {VERSION}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    polygons = {ident: poly for ident, poly, tags in features
                if grid.polygon.covers(poly) and poly.area >= 30
                and tags.get("building:part") not in {"roof", "spire", "tower"}}
    evidence = reduced_inputs(output, grid, polygons, survey, cache, True)
    with (output / "native.log").open("w") as log:
        subprocess.run([str(binary), "-j", "4", "--lod22", "--id-attribute", "osm_id", "--srs", f"EPSG:{UTM}",
                        "reduced.laz", "footprints.geojson", "native"], cwd=output, env=env,
                       stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
    z,x = np.mgrid[0:grid.height:20, 0:grid.width:20]
    origin = np.array([grid.width/2, np.floor(np.nanmin(survey.ground(x,z))),grid.height/2])
    rows = {}
    for ident, candidates in native_pieces(output).items():
        if len(candidates) == 1:
            feature, transform = candidates[0]
            rows[ident] = convert(ident, feature, transform, grid, origin, output / "models",
                                  model_format=model_format)
    record = dict(origin=origin.tolist(), construction_snapshot=dict(map=source["responses_sha256"],
        survey=survey.provenance["primary_lidar"]["snapshot_manifest_sha256"]), imagery_sha256=None,
        features=rows, version=VERSION, evidence=evidence, model_format=model_format)
    recover_guides(output, grid, record)
    write_json(output / "run.json", record)
    print("Roof candidates",dict(Counter(r["status"] for r in rows.values())),flush=True)
    return output


def replay_roof_guides(source, output, grid):
    """Regenerate the frozen roof guides from the original Roofer CityJSON records."""
    record = json.loads((source/"run.json").read_text())
    if record.get("model_format", "glb") != "glb":
        raise ValueError("Expected a legacy Roofer snapshot with its raw CityJSON records")
    pieces = native_pieces(source)
    destination = output/"models"
    destination.mkdir(parents=True, exist_ok=False)
    origin = np.asarray(record["origin"])
    for ident, old in record["features"].items():
        if old["status"] != "exported":
            continue
        (feature, transform), = pieces[ident]
        if "skipped_quantized_surfaces" in old:
            row = recover_surface(ident,feature,transform,grid,origin,destination,model_format="npz")
        else:
            row = convert(ident,feature,transform,grid,origin,destination,model_format="npz")
        if row is None or row.get("triangles") != old["triangles"]:
            raise ValueError(f"Roofer triangulation changed for {ident}")
        old["sha256"] = row["sha256"]
    record["model_format"] = "npz"
    write_json(output/"run.json",record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Frozen Berkeley Roofer folder containing raw CityJSON")
    parser.add_argument("output",type=Path,help="New folder for the native roof arrays")
    args = parser.parse_args()
    replay_roof_guides(args.source,args.output,Grid())
