"""Inspect the frozen per-frame permanent-architecture zones independently of whole-scene ties."""

import json
import sqlite3
from itertools import combinations

from match import features, pair
from metadata import HERE, OUT


def main():
    endpoints = json.loads((HERE / "street-observations.json").read_bytes())
    extra = json.loads((HERE / "bridge-observations.json").read_bytes())
    original = json.loads((HERE / "photo-audit.json").read_bytes())
    masks = (
        original["street_masks"]
        + json.loads((HERE / "bridge-mask.json").read_bytes())["polygons"]
    )
    rows = endpoints + extra
    descriptions = [
        features(
            OUT / "street" / (r["id"] + ".jpg"), m, original["street_display_size"]
        )
        for r, m in zip(rows, masks, strict=True)
    ]
    results = []
    for i, j in combinations(range(len(rows)), 2):
        out = pair(
            descriptions[i], descriptions[j], modes=("architectural_homography",)
        )
        results.append(
            {
                "ids": [rows[i]["id"], rows[j]["id"]],
                "same_drive": rows[i]["sequence"] == rows[j]["sequence"],
                **out,
            }
        )
    counts = {}
    for name in ["colmap-model", "colmap-bridge-model"]:
        db = sqlite3.connect(OUT / name / "colmap.db")
        counts[name] = [
            {
                "config": r[0],
                "database_pairs": r[1],
                "largest_verified_match_count": r[2],
            }
            for r in db.execute(
                "SELECT config,count(*),max(rows) FROM two_view_geometries GROUP BY config"
            )
        ]
        db.close()
    record = {
        "scope": "The masks include adjacent faces of the documented building. A passing correspondence alone cannot associate a face with the metric scan.",
        "comparisons": results,
        "whole_image_db": counts,
    }
    (HERE / "bridge-matches.json").write_text(
        json.dumps(record, indent=1, sort_keys=True) + "\n"
    )
    print(
        [
            (r["ids"], r["architectural_homography"]["inliers"])
            for r in results
            if r["numeric_same_surface_gate"]
        ]
    )


if __name__ == "__main__":
    main()
