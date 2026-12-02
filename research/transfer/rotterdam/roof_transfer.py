"""Apply the frozen Berkeley roof fit to supplied Dutch survey geometry."""

import argparse
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from runpy import run_path

import numpy as np
import rasterio
import shapely
import trimesh
from rasterio.windows import from_bounds

from worldblox.experiment import mesh_heights
from worldblox.terrain_fit import raster_centers

ROOT = Path(__file__).resolve().parents[3]
FITTER = ROOT / "research/berkeley/roof-residuals"
METHODS = ("survey", "flat", "refit")


def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_surface(path, native):
    uri = path
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            (name,) = [n for n in archive.namelist() if n.lower().endswith(".tif")]
        uri = f"zip://{path.resolve()}!{name}"
    with rasterio.open(uri) as src:
        if src.crs.to_epsg() not in (28992, 7415) or (
            src.transform.a,
            src.transform.e,
        ) != (0.5, -0.5):
            raise ValueError("Unexpected surface raster CRS or resolution")
        x, y = native.T
        window = from_bounds(
            x.min() - 0.25,
            y.min() - 0.25,
            x.max() + 0.25,
            y.max() + 0.25,
            src.transform,
        )
        transform = src.window_transform(window)
        pixels = (
            src.read(1, window=window, masked=True).astype("float64").filled(np.nan)
        )
        r, c = rasterio.transform.rowcol(transform, x, y)
        cx, cy = rasterio.transform.xy(transform, r, c)
        if not (
            np.allclose(x, cx, rtol=0, atol=1e-7)
            and np.allclose(y, cy, rtol=0, atol=1e-7)
        ):
            raise ValueError("Requested sites do not coincide with the native raster")
        return pixels[r, c]


def footprint(mesh):
    triangles = mesh.vertices[mesh.faces][:, :, [0, 2]]
    return shapely.union_all(shapely.polygons(triangles))


def run(folder, assets, surface_folder):
    sys.path.insert(0, str(FITTER))
    fit_mesh = run_path(str(FITTER / "evaluate.py"))["fit_mesh"]
    manifest = json.loads((folder / "buildings.json").read_text())
    documents = folder / "rotterdam.json"
    if hash_file(documents) != manifest["source_sha256"]:
        raise ValueError("Source acquisition labels do not belong to the input mesh")
    acquisitions = {
        key: obj.get("attributes", {}).get("b3_pw_bron")
        for feature in json.loads(documents.read_text())["features"]
        for key, obj in feature["CityObjects"].items()
        if obj["type"] == "Building"
    }
    source = folder / "buildings.glb"
    if hash_file(source) != manifest["sha256"]:
        raise ValueError("Source GLB disagrees with its receipt")
    city = trimesh.load(source, force="scene", process=False)
    origin = np.array(manifest["origin_native_east_north_up_m"])
    native_bounds = np.array(manifest["native_bounds_m"])
    native = raster_centers(native_bounds[:, :2].ravel(), 0.5, (0.25, 0.25))
    xy = (native - origin[:2]) * (1, -1)
    paths = {
        name: surface_folder / f
        for name, f in (
            ("construction", "ahn5-dsm.tif"),
            ("evaluation", "ahn4-dsm.zip"),
        )
    }
    primary = read_surface(paths["construction"], native) - origin[2]
    scenes = {m: trimesh.Scene() for m in METHODS}
    parents = defaultdict(list)
    fitting = {}
    for item in manifest["nodes"]:
        if item["kind"] != "RoofSurface":
            continue
        name = item["node"]
        (parent,) = item["parents"]
        if acquisitions[parent] != "ahn5":
            continue
        parents[parent].append(name)
        transform, geometry = city.graph[name]
        mesh = city.geometry[geometry].copy()
        mesh.apply_transform(transform)
        inside = shapely.contains_xy(footprint(mesh).buffer(-1), *xy.T)
        usable = inside & np.isfinite(primary)
        adjusted, stats = fit_mesh(mesh, xy[usable], primary[usable])
        fitting[name] = stats
        flat = mesh.copy()
        flat.vertices[:, 1] = (
            np.median(primary[usable])
            if usable.any()
            else np.median(mesh.vertices[:, 1])
        )
        for label, variant in zip(METHODS, (mesh, flat, adjusted), strict=True):
            scenes[label].add_geometry(variant, geom_name=name, node_name=name)

    def credit(tree):
        tree["asset"]["copyright"] = (
            f"{manifest['credit']} | {manifest['license_url']} | AHN5: Het Waterschapshuis (CC BY)"
        )
        tree["asset"]["extras"] = {
            "source": manifest["source_url"],
            "source_crs": manifest["source_crs"],
            "origin_native_east_north_up_m": manifest["origin_native_east_north_up_m"],
            "use": "Roof-only geometry comparison, RD New/NAP. Local axes east, up, south.",
        }

    digests = {}
    for label, scene in scenes.items():
        out = assets / f"roofs-{label}.glb"
        out.write_bytes(scene.export(file_type="glb", tree_postprocessor=credit))
        digests[label] = hash_file(out)
        scenes[label] = trimesh.load(out, force="scene", process=False)
    reference = read_surface(paths["evaluation"], native) - origin[2]
    records = []
    for parent, names in parents.items():
        models = {
            m: trimesh.util.concatenate([s.geometry[n] for n in names])
            for m, s in scenes.items()
        }
        inside = shapely.contains_xy(footprint(models["survey"]).buffer(-1), *xy.T)
        predictions = {m: mesh_heights(s, xy[inside]) for m, s in models.items()}
        roof_hits = np.isfinite(predictions["survey"])
        if any(
            not np.array_equal(np.isfinite(h), roof_hits) for h in predictions.values()
        ):
            raise ValueError("A candidate changed roof coverage")
        paired = (
            np.isfinite(reference[inside]) & np.isfinite(primary[inside]) & roof_hits
        )
        record = {
            "parent": parent,
            "parts": names,
            "paired": int(paired.sum()),
            "eligible_interior_sites": int(inside.sum()),
        }
        if paired.sum() >= 20:
            record["p90_absolute_m"] = {
                m: float(np.quantile(abs(h[paired] - reference[inside][paired]), 0.9))
                for m, h in predictions.items()
            }
        records.append(record)
    scored = [r["p90_absolute_m"] for r in records if "p90_absolute_m" in r]
    return {
        "source_glb_sha256": manifest["sha256"],
        "roofs_glb_sha256": digests,
        "source_surfaces_sha256": {k: hash_file(v) for k, v in paths.items()},
        "recorded_3dbag_source_sha256": manifest["source_sha256"],
        "excluded_source_parents": {
            k: v for k, v in acquisitions.items() if v != "ahn5"
        },
        "returned_source_parents": len(acquisitions),
        "triangles": {
            m: sum(len(g.faces) for g in scene.geometry.values())
            for m, scene in scenes.items()
        },
        "scored_parents": len(scored),
        "scored_common_sites": sum(
            r["paired"] for r in records if "p90_absolute_m" in r
        ),
        "mean_building_p90_m": {
            m: float(np.mean([r[m] for r in scored])) for m in METHODS
        },
        "above_2m": {m: sum(r[m] > 2 for r in scored) for m in METHODS},
        "refit_improved_by_5cm": sum(r["refit"] < r["survey"] - 0.05 for r in scored),
        "refit_worsened_by_5cm": sum(r["refit"] > r["survey"] + 0.05 for r in scored),
        "per_part_fit": fitting,
        "buildings": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("build/rotterdam-cityjson"))
    parser.add_argument(
        "--surfaces", type=Path, default=Path("build/rotterdam-cityjson")
    )
    parser.add_argument(
        "--assets", type=Path, default=Path("build/rotterdam-cityjson/roof-transfer")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.assets.mkdir(exist_ok=True, parents=True)
    result = run(args.folder, args.assets, args.surfaces)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["scored_parents"],
        result["scored_common_sites"],
        result["mean_building_p90_m"],
    )
