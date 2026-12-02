"""Fit a footprint-only height prior and run it through the ordinary world mesh compiler."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

HERE = Path(__file__).resolve().parent
BUILD = Path("build/global-height-prior")
CFG = json.loads((HERE / "regions.json").read_bytes())


def descriptor(poly):
    sides = np.linalg.norm(
        np.diff(np.asarray(poly.minimum_rotated_rectangle.exterior.coords), axis=0),
        axis=1,
    )
    return [
        np.log(poly.area),
        np.log(sides.max() / sides.min()),
        np.log(poly.length**2 / (4 * np.pi * poly.area)),
    ]


def examples(city, bounds):
    path = BUILD / "data" / (city + ".geojson")
    grid = Grid(bounds)
    samples = []
    for f in json.loads(path.read_bytes())["features"]:
        p = f["properties"]
        h = p.get("height")
        if (
            h is None
            or not 2 <= h <= 200
            or p.get("has_parts")
            or p.get("is_underground")
        ):
            continue
        if {s["dataset"] for s in p["sources"]} != {"OpenStreetMap"}:
            continue
        poly = shapely.transform(shape(f["geometry"]), grid.project, interleaved=False)
        if (
            poly.geom_type != "Polygon"
            or not poly.is_valid
            or poly.area < 4
            or not grid.polygon.covers(poly)
        ):
            continue
        samples.append((str(f["id"]), [*descriptor(poly), h]))
    samples.sort(key=lambda item: hashlib.sha256(item[0].encode()).digest())
    return np.array([a for _, a in samples[:1000]]), len(samples)


class Prior:
    def __init__(self, samples):
        self.scale = np.maximum(samples[:, :3].std(axis=0), 1e-6)
        self.tree = cKDTree(samples[:, :3] / self.scale)
        self.labels = samples[:, 3]

    def predict(self, x):
        _, idx = self.tree.query(x / self.scale, k=25)
        return np.median(self.labels[idx], axis=-1)


def main(city):
    groups = {}
    sizes = {}
    for name, bounds in CFG["train"].items():
        groups[name], sizes[name] = examples(name, bounds)
    scores = {}
    for name, v in groups.items():
        train = np.vstack([g for k, g in groups.items() if k != name])
        pred = Prior(train).predict(v[:, :3])
        scores[name] = {
            "n": len(v),
            "median_absolute_error_m": [
                float(np.median(abs(v[:, 3] - h)))
                for h in (8, np.median(train[:, 3]), pred)
            ],
        }
    model = Prior(np.vstack(list(groups.values())))
    grid = Grid(CFG["evaluation"][city])
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    features, scenery, src = load_map(grid, Path(".cache/osm"))
    used = {}
    inputs = []
    for fid, poly, tags in features:
        if (
            tags.get("building:part", "no") == "no"
            and "." not in fid
            and not tags.get("height")
            and not tags.get("building:levels")
            and tags.get("building")
            not in {"garage", "garages", "shed", "kiosk", "carport", "roof", "bridge"}
            and grid.polygon.covers(poly)
            and poly.area >= 4
        ):
            predicted = float(model.predict(np.array(descriptor(poly))))
            used[fid] = predicted
            tags = {**tags, "height": str(predicted)}
        inputs.append((fid, poly, tags))
    output = BUILD / (city + "-experimental")
    if output.exists():
        raise FileExistsError(output)
    src = {
        **src,
        "experimental_height_estimates": {
            "model": "25 nearest external OSM height labels by standardized footprint measurements",
            "height_m_by_feature": used,
        },
    }
    compile_region(
        grid,
        survey,
        inputs,
        scenery,
        src,
        output,
        DEFAULT_POLICY,
        registered_facades=False,
    )
    write_json(
        output / "trial.json",
        {
            "available_labels": sizes,
            "retained_labels": {k: len(a) for k, a in groups.items()},
            "mae_columns": ["8_m", "pooled_median", "nearest_25"],
            "geographic_folds": scores,
            "predicted_height_m": used,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=CFG["evaluation"])
    main(parser.parse_args().city)
