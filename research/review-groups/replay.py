"""Reproduce the three development packets and verify withheld labels cannot affect them."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from worldblox.export import write_json
from worldblox.review_groups import group_review

REGIONS = {
    "berkeley-west": (
        "berkeley-fit-with-landmark-review",
        [f"r{row:02d}_c{col:02d}" for row in range(6) for col in range(4)],
    ),
    "nairobi": ("nairobi-regional-review", ["r00_c00", "r01_c00"]),
    "pacific": ("pacific-regional-review", ["r00_c00", "r01_c00"]),
}


def verify_isolation(source, selected, packet):
    # Poison all labels outside the allow-list and aggregate statistics spanning the
    # full region. Leave only geometry identity and membership needed for exclusion.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        summary = json.loads((source / "summary.json").read_text())
        write_json(
            dest / "summary.json",
            {k: summary[k] for k in ("assembly_sha256", "bounds_wsen")},
        )
        buildings = json.loads((source / "buildings.json").read_text())
        for f in buildings["features"]:
            if f["owner_tile"] not in selected:
                f["independent_roof"] = None
        buildings["features"].reverse()
        write_json(dest / "buildings.json", buildings)
        env = json.loads((source / "environment.json").read_text())
        env["tiles"] = {
            key: (data if key in selected else None)
            for key, data in env["tiles"].items()
        }
        env["totals"] = None
        write_json(dest / "environment.json", env)
        with (dest / "work-queue.jsonl").open("w") as out:
            for line in reversed(
                (source / "work-queue.jsonl").read_text().splitlines()
            ):
                row = json.loads(line)
                if row["tile"] not in selected:
                    row = {"tile": row["tile"], "withheld": True}
                out.write(json.dumps(row) + "\n")
        if group_review(dest, list(reversed(selected)) + selected[:1]) != packet:
            raise ValueError("Packet changed when withholding outside-region labels")


def replay(builds, output):
    output.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for name, (review, tiles) in REGIONS.items():
        directory = builds / review
        packet = group_review(directory, tiles)
        verify_isolation(directory, tiles, packet)
        path = output / (name + ".json")
        write_json(path, packet)
        receipt[name] = {
            "packet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "assembly_sha256": packet["assembly_sha256"],
            "labels_outside_selected_tiles_removed_without_changing_packet": True,
            "tile_order_and_duplicate_tile_invariant_verified": True,
        }
    write_json(output / "verification.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builds", type=Path, default=Path("build"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.builds, args.output)
