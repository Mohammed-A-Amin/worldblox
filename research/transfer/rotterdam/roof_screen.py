"""Replay a predeclared construction-only review queue on three new Dutch blocks."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BOUNDS = (
    "91300,435000,91400,435100",
    "93000,436750,93100,436850",
    "93800,433950,93900,434050",
)
THRESHOLDS = {1: 0.8928244882134831, 2: 1.8174287214939442}
HERE = Path(__file__).resolve().parent


def prepare_page(folder, url, raw):
    folder.mkdir(exist_ok=True, parents=True)
    source = folder / "rotterdam.json"
    source.write_bytes(raw)
    if not json.loads(raw)["features"]:
        return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "worldblox.cityjson_buildings",
            str(source),
            str(folder / "buildings.glb"),
            "--source-url",
            url,
            "--credit",
            "© 3DBAG by tudelft3d and 3DGI",
            "--credit-url",
            "https://docs.3dbag.nl/en/copyright/",
            "--license-url",
            "https://creativecommons.org/licenses/by/4.0/",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(HERE / "roof_transfer.py"),
            "--folder",
            str(folder),
            "--assets",
            str(folder / "roofs"),
            "--output",
            str(folder / "results.json"),
        ],
        check=True,
    )


def page_records(folder, raw, block):
    result = json.loads((folder / "results.json").read_text())
    if result["recorded_3dbag_source_sha256"] != sha256(raw).hexdigest():
        raise ValueError(
            "Scores and acquisition metadata belong to different snapshots"
        )
    rows = []
    for building in result["buildings"]:
        scores = [
            result["per_part_fit"][name]["primary_p90_m"] for name in building["parts"]
        ]
        rows.append(
            {
                "parent": building["parent"],
                "block": block,
                "primary_p90_m": max(scores) if None not in scores else None,
                "evaluation_p90_m": building.get("p90_absolute_m", {}).get("survey"),
                "paired_sites": building["paired"],
            }
        )
    return rows, result["excluded_source_parents"]


def evaluate(rows, threshold, cutoff):
    declared = [r for r in rows if r["primary_p90_m"] is not None]
    scored = [r for r in declared if r["evaluation_p90_m"] is not None]
    positives = [r for r in scored if r["evaluation_p90_m"] > threshold]
    found = [r for r in positives if r["primary_p90_m"] >= cutoff]
    routed = [r for r in scored if r["primary_p90_m"] >= cutoff]
    unavailable = [r for r in rows if r["primary_p90_m"] is None]
    return {
        "threshold_m": threshold,
        "cutoff_m": cutoff,
        "eligible_source_buildings": len(rows),
        "routed_before_seeing_evaluation": sum(
            r["primary_p90_m"] >= cutoff for r in declared
        ),
        "automatic_before_seeing_evaluation": sum(
            r["primary_p90_m"] < cutoff for r in declared
        ),
        "missing_construction_score": len(unavailable),
        "known_failures_without_construction_score": sum(
            r["evaluation_p90_m"] is not None and r["evaluation_p90_m"] > threshold
            for r in unavailable
        ),
        "independently_scored_with_signal": len(scored),
        "routed_with_evaluation": len(routed),
        "known_failures_with_signal": len(positives),
        "caught": len(found),
        "missed": len(positives) - len(found),
        "false_alerts_with_evaluation": len(routed) - len(found),
        "known_miss_ids": [
            r["parent"] for r in positives if r["primary_p90_m"] < cutoff
        ],
        "chance_expected_caught_at_same_measured_workload": len(routed)
        * len(positives)
        / len(scored)
        if scored
        else None,
    }


def run(cache, prepare):
    calibration = set()
    for name in ("roof-transfer.json", "roof-second.json"):
        record = json.loads((HERE / name).read_text())
        calibration.update(r["parent"] for r in record["buildings"])
        calibration.update(record["excluded_source_parents"])
    seen, rows, pages, excluded = set(), [], [], {}
    for n, bbox in enumerate(BOUNDS, 1):
        url = f"https://api.3dbag.nl/collections/pand/items?bbox={bbox}&limit=1000"
        folder = cache / f"block-{n}"
        objects = set()
        while url:
            raw = (
                urlopen(url, timeout=45).read()
                if prepare
                else (folder / "rotterdam.json").read_bytes()
            )
            if prepare:
                prepare_page(folder, url, raw)
            page = json.loads(raw)
            expected = int(page["numberMatched"])
            if int(page["numberReturned"]) != len(page["features"]):
                raise ValueError("Incomplete feature array")
            pages.append(
                {
                    "block": n,
                    "url": url,
                    "sha256": sha256(raw).hexdigest(),
                    "features": len(page["features"]),
                }
            )
            for feature in page["features"]:
                objects.update(feature["CityObjects"])
            if page["features"]:
                new, different_source = page_records(folder, raw, n)
                encountering = {r["parent"] for r in new} | different_source.keys()
                if encountering & (seen | calibration):
                    raise ValueError(
                        "Evaluation and calibration blocks or pages have overlapping parents"
                    )
                seen.update(encountering)
                rows.extend(new)
                excluded.update(different_source)
            url = next(
                (link["href"] for link in page["links"] if link["rel"] == "next"), None
            )
            folder = folder.with_name(folder.name + "-next")
        if len(objects) != expected:
            raise ValueError(f"Block {n} is missing source objects")
    return {
        "pages": pages,
        "unique_returned_buildings": len(seen),
        "excluded_other_source": dict(Counter(excluded.values())),
        "operating_points": [
            evaluate(rows, threshold, cutoff)
            for threshold, cutoff in THRESHOLDS.items()
        ],
        "records": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/rotterdam-screen"))
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Fetch the public query pages and generate their source and comparison meshes",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.cache, args.prepare)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["operating_points"], indent=2))
