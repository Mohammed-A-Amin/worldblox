"""Check a map's building-effective dates against a primary survey acquisition year."""

import argparse
import json
import re
from pathlib import Path

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def check(region, cache, year):
    info = json.loads((region / "manifest.json").read_bytes())
    sources = json.loads((region / "sources.json").read_bytes())
    ids = {r["id"] for r in info["features"]}
    grid = Grid(info["bounds_wsen"], info["tile_size_m"])
    feats, _, osm = load_map(grid, cache / "osm")
    if osm["responses_sha256"] != sources["map"]["responses_sha256"]:
        raise ValueError("Map snapshot changed")
    rows = []
    for i, _, tags in sorted(feats, key=lambda r: r[0]):
        if i not in ids:
            continue
        date = tags.get("start_date")
        match = re.fullmatch(
            r"(\d{4})(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)?", date or ""
        )
        status = (
            "unknown_start_date"
            if not match
            else ("check_newer_source" if int(match[1]) > year else "no_later_map_date")
        )
        rows.append(
            {"id": i, "name": tags.get("name"), "start_date": date, "status": status}
        )
    return {
        "acquisition_end_year": year,
        "source_work_unit": sources["survey"].get("primary_lidar", {}).get("dataset"),
        "osm_response_sha256": osm["responses_sha256"],
        "features": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", type=Path)
    p.add_argument("--acquisition-end-year", type=int, required=True)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write_json(a.output, check(a.region, a.cache, a.acquisition_end_year))
