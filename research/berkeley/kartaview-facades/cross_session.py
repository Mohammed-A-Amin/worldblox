"""Test cross-year two-view imagery against the frozen construction set without modifying its sparse model."""

import argparse
import hashlib
import itertools
import json
import shutil
from pathlib import Path

import pycolmap as pc
from pyproj import Geod
from sparse_fit import CACHE, HERE, inputs

from worldblox.export import write_json


def baseline(group):
    gps = Geod(ellps="WGS84")
    return max(
        gps.inv(float(a["lng"]), float(a["lat"]), float(b["lng"]), float(b["lat"]))[2]
        for a, b in itertools.combinations(group, 2)
    )


def pairs(db, images, meta):
    records = []
    for a, b in itertools.combinations(sorted(images, key=lambda i: i.image_id), 2):
        r, s = (meta[i.name] for i in (a, b))
        g = db.read_two_view_geometry(a.image_id, b.image_id)
        records.append(
            {
                "ids": [r["id"], s["id"]],
                "cross_year": r["sequence"] != s["sequence"] and r["role"] != s["role"],
                "same_sequence": r["sequence"] == s["sequence"],
                "verified_inliers": len(g.inlier_matches),
                "configuration": pc.TwoViewGeometryConfiguration(g.config).name,
            }
        )
    return records


def evaluate(feature, folder):
    construction, reserved = inputs(feature)
    base = folder / "fit"
    result = json.loads((base / "result.json").read_bytes())
    split = json.loads((HERE / "split.json").read_bytes())["sites"][feature]
    assert (
        result["construction_images"] == len(construction)
        and result["reserved_images_read"] == 0
    )
    work = folder / "cross_year"
    work.mkdir(exist_ok=False)
    target = work / "images"
    target.mkdir()
    dbpath = work / "evaluation.db"
    shutil.copyfile(base / "colmap.db", dbpath)
    mr = {}
    for role, rows in [("construction", construction), ("reserved", reserved)]:
        for r in rows:
            name = r["sha1"] + ".jpg"
            src = CACHE / name
            assert hashlib.sha256(src.read_bytes()).hexdigest() == r["sha256"]
            (target / name).hardlink_to(src)
            mr[name] = {**r, "role": role}
    pc.extract_features(
        dbpath,
        target,
        extraction_options={"max_image_size": 2000, "num_threads": 4},
        device=pc.Device.cpu,
    )
    pc.match_exhaustive(
        dbpath,
        matching_options={"num_threads": 4},
        verification_options={"ransac": {"random_seed": 42}},
        device=pc.Device.cpu,
    )
    with pc.Database.open(dbpath) as db:
        images = db.read_all_images()
        assert {im.name for im in images} == set(mr)
        records = pairs(db, images, mr)

    def by_kind(cases):
        return {
            "pairs_tested": len(cases),
            "pairs_with_15_geometrically_verified_inliers": sum(
                p["verified_inliers"] >= 15 for p in cases
            ),
            "max_geometrically_verified_inliers": max(
                (p["verified_inliers"] for p in cases), default=0
            ),
        }

    return {
        "site": split["name"],
        "feature": feature,
        "construction_fit": result,
        "cross_year": by_kind([p for p in records if p["cross_year"]]),
        "within_sequence": by_kind([p for p in records if p["same_sequence"]]),
        "different_construction_sequences": by_kind(
            [p for p in records if not (p["same_sequence"] or p["cross_year"])]
        ),
        "per_sequence": [
            {
                "anchor": g["anchor"],
                "role": g["role"],
                "sequence": g["frames"][0]["sequenceId"],
                "max_GPS_distance_within_snippet_m": baseline(g["frames"]),
                "reported_GPS_accuracy_range_m": [
                    min(float(f["gpsAccuracy"]) for f in g["frames"]),
                    max(float(f["gpsAccuracy"]) for f in g["frames"]),
                ],
            }
            for g in split["groups"]
        ],
        "all_pairs": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("feature")
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write_json(
        args.folder / "cross-year-result.json", evaluate(args.feature, args.folder)
    )
