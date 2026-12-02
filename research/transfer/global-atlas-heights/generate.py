"""Build from the same ordinary inputs, replacing only matched fallback heights."""

import argparse
import json
from collections import Counter
from pathlib import Path

import shapely

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def main(city):
    atlas = json.loads(Path(f".cache/global-building-atlas/{city}.json").read_bytes())
    grid = Grid(atlas["bounds"])
    rows = atlas["rows"]
    polygons = [
        shapely.transform(
            shapely.from_wkb(bytes.fromhex(row["geometry"])),
            grid.project,
            interleaved=False,
        )
        for row in rows
    ]
    index = shapely.STRtree(polygons)
    features, scenery, sources = load_map(grid, Path(".cache/osm"))
    # Freeze the same population as P17. Its predicted values are never used.
    eligible = json.loads(
        Path(f"build/global-height-prior/{city}-experimental/trial.json").read_bytes()
    )["predicted_height_m"]
    matches = {}
    for fid, poly, _ in features:
        if fid not in eligible:
            continue
        scores = []
        for i in index.query(poly):
            other = polygons[i]
            if not other.is_valid or not other.area:
                continue
            shared = poly.intersection(other).area
            scores.append((shared / (poly.area + other.area - shared), int(i)))
        scores.sort(reverse=True)
        if not scores:
            continue
        score, i = scores[0]
        if (
            score >= 0.7
            and (len(scores) == 1 or score - scores[1][0] >= 0.1)
            and 2 <= rows[i]["height"] <= 200
        ):
            matches[fid] = (i, score)
    usage = Counter(i for i, _ in matches.values())
    records = {
        fid: {k: rows[i][k] for k in ("source", "id", "height", "var")} | {"iou": score}
        for fid, (i, score) in matches.items()
        if usage[i] == 1
    }
    inputs = [
        (fid, p, t | {"height": str(records[fid]["height"])} if fid in records else t)
        for fid, p, t in features
    ]
    attribution = {
        "dataset": "GlobalBuildingAtlas LoD1, Zhu et al., CC BY-NC 4.0",
        "source_file": atlas["path"],
        "matched_predictions": records,
    }
    output = Path("build/global-atlas-heights") / city
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    compile_region(
        grid,
        survey,
        inputs,
        scenery,
        sources | {"atlas_height_trial": attribution},
        output,
        DEFAULT_POLICY,
        registered_facades=False,
    )
    write_json(
        output / "trial.json",
        {
            "eligible": len(eligible),
            "extracted": len(rows),
            "predicted_height_m": {fid: r["height"] for fid, r in records.items()},
        },
    )
    print(city, len(records), "matched of", len(eligible))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("city", choices=["berkeley", "nairobi"])
    main(p.parse_args().city)
