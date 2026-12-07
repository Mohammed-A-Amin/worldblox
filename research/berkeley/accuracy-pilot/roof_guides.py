"""Generate source-matched Roofer guides from 30 cm cells of real LiDAR returns."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
import trimesh

from research.berkeley.roofer.campus import convert, reduced_inputs
from research.berkeley.roofer.run import UTM, VERSION
from sites import SITES
from worldblox.cityjson_buildings import MATERIAL_COLORS, _triangulate_surface
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.roof_fit import store_guide_arrays
from worldblox.survey import prepare_survey


def recover_surface(fid, feature, transform, grid, origin, destination, *, model_format="glb"):
    """Recover quantization-collapsed native faces, or keep remaining roofs as guides."""
    coords=np.asarray(feature["vertices"])*transform["scale"]+transform["translate"]
    to_lonlat=Transformer.from_crs(UTM,4326,always_xy=True)
    roof, complete = [], []
    skipped=0
    for obj in feature["CityObjects"].values():
        for geo in obj.get("geometry",[]):
            if geo["type"]!="Solid" or str(geo["lod"])!="2.2":
                continue
            semantics=geo["semantics"]
            for shell, labels in zip(geo["boundaries"],semantics["values"],strict=True):
                for rings,label in zip(shell,labels,strict=True):
                    kind=semantics["surfaces"][label]["type"]
                    try:
                        mesh=_triangulate_surface(coords,rings)
                    except ValueError:
                        mesh=None
                    if mesh is None:
                        skipped+=1
                        continue
                    x,z=grid.project(*to_lonlat.transform(mesh.vertices[:,0],mesh.vertices[:,1]))
                    mesh.vertices=np.column_stack((x,mesh.vertices[:,2],z))-origin
                    mesh.visual.face_colors=MATERIAL_COLORS[kind]
                    complete.append(mesh)
                    if kind=="RoofSurface":
                        if (mesh.face_normals[:,1]<0).all():
                            mesh.invert()
                        roof.append(mesh)
    if not roof:
        return None
    candidate=trimesh.util.concatenate(complete)
    candidate.merge_vertices(merge_tex=True,merge_norm=True)
    candidate.fix_normals(multibody=True)
    roof_only=not candidate.is_volume or not candidate.nondegenerate_faces().all()
    if roof_only:
        candidate=trimesh.util.concatenate(roof)
    path=destination/(fid+"."+model_format)
    if model_format=="npz":
        digest=store_guide_arrays(path,candidate)
    else:
        scene=trimesh.Scene()
        scene.add_geometry(candidate,geom_name=fid,node_name=fid)
        scene.export(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(status="exported",triangles=len(candidate.faces),roof_only=roof_only,
                skipped_quantized_surfaces=skipped,sha256=digest)


def native_pieces(folder):
    pieces = defaultdict(list)
    for path in sorted((folder / "native").glob("*.city.jsonl")):
        with path.open() as stream:
            transform = json.loads(next(stream))["transform"]
            for line in stream:
                if line.strip():
                    feature = json.loads(line)
                    pieces[feature["id"]].append((feature, transform))
    return pieces


def recover_guides(folder, grid, record):
    pieces = native_pieces(folder)
    for fid, row in record["features"].items():
        if row["status"] != "unusable_solid" or len(pieces[fid]) != 1:
            continue
        feature, transform = pieces[fid][0]
        recovered = recover_surface(fid,feature,transform,grid,np.array(record["origin"]),folder/"models",
                                    model_format=record.get("model_format","glb"))
        if recovered:
            row.update(recovered)
    record["surface_recovery"] = 1
    write_json(folder/"run.json", record)
    return record


def guides(name, output, cache, baseline, binary, env):
    grid = Grid(SITES[name])
    old = json.loads((baseline / name / "candidate-source/manifest.json").read_text())
    features, _, source = load_map(grid, cache / "osm", building_passages=True)
    survey = prepare_survey(grid, cache / "worldblox", source="alameda")
    origin = old["assembled_origin_east_up_south_m"]
    folder = (output / name / "roof-guides").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = dict(map=source["responses_sha256"],
                    survey=survey.provenance["primary_lidar"]["snapshot_manifest_sha256"])
    image_hash = survey.provenance["naip"]["sha256"]
    receipt = folder / "run.json"
    if receipt.exists():
        existing = json.loads(receipt.read_text())
        if existing["construction_snapshot"] == snapshot and existing["imagery_sha256"] == image_hash:
            return existing if existing.get("surface_recovery") else recover_guides(folder,grid,existing)
        raise ValueError(f"Cannot reuse a different survey in {folder}")
    (folder / "models").mkdir(exist_ok=True)
    footprints = {fid: polygon for fid, polygon, tags in features
                  if grid.polygon.covers(polygon) and polygon.area >= 30
                  and fid.split(":")[0] != "w24024509" and tags.get("name") != "South Hall"}
    inputs = reduced_inputs(folder, grid, footprints, survey, cache, decimate=True)
    with (folder / "native.log").open("w") as log:
        subprocess.run([binary, "-j", "4", "--lod22", "--id-attribute", "osm_id",
                        "--srs", "EPSG:32610", "reduced.laz", "footprints.geojson", "native"],
                       cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=300, check=True)
    pieces = native_pieces(folder)
    rows = {}
    for fid in sorted(footprints):
        results = pieces[fid]
        if len(results) == 1:
            feature, transform = results[0]
            rows[fid] = convert(fid, feature, transform, grid, origin, folder / "models")
        else:
            rows[fid] = dict(status="missing_or_multipart", native_parts=len(results))
    record = dict(construction_snapshot=snapshot, imagery_sha256=image_hash, origin=origin,
                  binary=VERSION, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  inputs=inputs, features=rows)
    return recover_guides(folder,grid,record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--cache", default=Path(".cache"), type=Path)
    parser.add_argument("--site", choices=SITES)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    env = {**os.environ, **{f"{name.upper()}_DATA": str(binary.parent.parent / "share" / name)
                           for name in ("gdal", "proj")}}
    with TemporaryDirectory() as scratch:
        if subprocess.check_output([binary, "--version"], cwd=scratch, env=env, text=True).strip() != VERSION:
            raise ValueError(f"Expected {VERSION}")
    for name in ([args.site] if args.site else SITES):
        result = guides(name, args.output, args.cache, args.baseline, binary, env)
        print(name, sum(r["status"] == "exported" for r in result["features"].values()),
              "solid roof guides", flush=True)
