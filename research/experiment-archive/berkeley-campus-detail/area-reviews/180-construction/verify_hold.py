import json
from pathlib import Path
import shutil

import numpy as np

from benchmark_native import read
from merge_checked_native import field, open_mapping
from probe import OUT, PLACE, EXPECTED, V19, WAYS, digest


def highest(row, category):
    return max((hit["elevation_m"] for hit in row["packed_hits"]
                if hit["category"] == category), default=None)


def comparisons(cells):
    return [{**row, "terrain_m": highest(row, "terrain"), "route_m": highest(row, "route")}
            for row in cells if row["ground_2021_m"] is not None and row["ground_2018_m"] is not None]


def summary(cells):
    result = {"matched_cells": len(cells)}
    for year in (2021, 2018):
        source = f"ground_{year}_m"
        terrain = [abs(row["terrain_m"] - row[source]) for row in cells]
        route = [abs(row["route_m"] - row[source]) for row in cells]
        result[str(year)] = {
            "terrain_mae_m": round(float(np.mean(terrain)), 6),
            "route_mae_m": round(float(np.mean(route)), 6),
            "route_closer_cells": sum(a < b for a, b in zip(route, terrain, strict=True)),
        }
    return result


def main():
    observation = read(OUT / "observation.json")
    assert digest(PLACE) == EXPECTED
    audit_path = V19 / "V19 Route centerline audit.json"
    audit = read(audit_path)
    assert audit["packed_place_sha256"] == EXPECTED
    ledger = {row["way"]: row for row in audit["routes"]}
    way_results = {}
    for way in WAYS:
        centerline = [row for row in observation["centerline"] if way in row["way"]]
        cells = [row for row in observation["footprint_ground_cells"] if way in row["way"]]
        buried = [{
            "east_south_m": row["east_south_m"],
            "route_m": highest(row, "route"), "terrain_m": highest(row, "terrain"),
            "depth_m": round(highest(row, "terrain") - highest(row, "route"), 6),
        } for row in centerline if highest(row, "terrain") - highest(row, "route") > .02]
        matched = comparisons(cells)
        assert (len(centerline), len(buried)) == (ledger[way]["positions"], ledger[way]["buried_over_2cm"])
        way_results[way] = {
            "centerline_positions": len(centerline),
            "terrain_hits": sum(highest(row, "terrain") is not None for row in centerline),
            "route_hits": sum(highest(row, "route") is not None for row in centerline),
            "buried_samples_before_and_after": [len(buried), len(buried)],
            "buried_samples": buried,
            "source_tread_count_before_and_after": [observation["source_tread_counts"][way]] * 2,
            "footprint_cells": len(cells),
            "observed_2021_cells": sum(row["ground_2021_m"] is not None for row in cells),
            "observed_2018_cells": sum(row["ground_2018_m"] is not None for row in cells),
            "survey_comparison_before_and_after": summary(matched),
            "matched_buried_footprint_cells": sum(row["terrain_m"] - row["route_m"] > .02 for row in matched),
        }

    candidate = OUT / "Haas Southern Stairs - Candidate Hold.rbxlx"
    shutil.copyfile(PLACE, candidate)
    candidate_hash = digest(candidate)
    assert candidate_hash == EXPECTED == digest(PLACE)
    with open_mapping(candidate) as packed:
        _, _, manifest = field(packed, "manifest")
        assert manifest["meshes"]

    receipt = {
        "status": "candidate_hold",
        "owner_tile": "r03_c07",
        "feature_ids": list(WAYS),
        "baseline_sha256": EXPECTED,
        "scope": "Preserve V19 concrete treads, terrain, adjacent routes and covered/no-interior geometry.",
        "cause": "The marked r03_c07_ground MeshPart intersects above the highest marked route triangles at each of the nine flagged centerline positions. Concrete is the only marked route mesh hit at those positions. Brick overlaps the concrete at two upper w1341433073 stations with positive route clearance.",
        "hold_reasons": {
            "w1341433073": "Independent ground support is absent at every buried centerline station. Its only matched footprint cell is at the upper, unburied end. The sparse lower 2021 observations cannot distinguish the true stair profile from nearby surfaces across the bends.",
            "w314733753": "The existing concrete generally tracks both flights better than the terrain at matched footprint cells. The 1 m class-2 cell means do not resolve the 20 individual treads or the edges needed to design a localized cut. A terrain-only cut or a rise added to the treads would be unsupported by the requested evidence.",
        },
        "ways": way_results,
        "packed_readback": {
            "candidate_sha256": candidate_hash,
            "byte_identical_to_frozen_v19": True,
            "packed_mesh_chunks": len(manifest["meshes"]),
            "changed_nodes": [],
            "changed_placements": [],
        },
        "merge_spec": {
            "key": "180-haas-southern-stairs",
            "baseline": str(PLACE),
            "patch": str(candidate),
            "patch_sha256": candidate_hash,
            "nodes": "(?!)",
        },
        "sources": {
            "centerline_audit": {"path": str(audit_path), "sha256": digest(audit_path)},
            "manifest": str(V19 / "Rebuilt/geometry/manifest.json"),
            "OSM": [f"https://www.openstreetmap.org/way/{way[1:]}" for way in WAYS],
            "2021": {"metadata": "https://www.fisheries.noaa.gov/inport/item/71712",
                     **observation["survey"]["primary_lidar"]},
            "2018_independent": {"metadata": "https://www.fisheries.noaa.gov/inport/item/58957",
                                 **observation["survey"]["evaluation_only_lidar"]},
            "matched_observations": str(OUT / "observation.json"),
        },
        "limitations": [
            "Unfilled 1 m class-2 ground cell means matched by cell center inside the pinned OSM footprint.",
            "The route audit projects onto packed walkable geometry and does not itself establish the real exposed surface or identify individual serialized treads within the batched concrete mesh.",
            "No Studio runtime or publication checks were performed.",
        ],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({way: way_results[way]["survey_comparison_before_and_after"] for way in WAYS}))
    print(f"Verified byte-identical native readback of {len(manifest['meshes'])} packed chunks")


if __name__ == "__main__":
    main()
