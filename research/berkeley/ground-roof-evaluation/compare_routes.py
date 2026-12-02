"""Summarize two Worldblox street reviews of the same source grid."""

import argparse
import json
from collections import Counter
from pathlib import Path

from worldblox.export import write_json


def snapshot(directory):
    def read(name):
        return json.loads((directory / name).read_bytes())

    review, manifest, verification = (
        read("street-review.json"),
        read("manifest.json"),
        read("verification.json"),
    )
    if review["tile_glbs_sha256"] != {
        tile["id"]: tile["sha256"] for tile in manifest["tiles"]
    }:
        raise ValueError("Street review and build refer to different tile exports")
    counts = Counter()
    errors = set()
    for way in review["ways"]:
        for hit in way["findings"]:
            counts[(way["kind"], hit["state"])] += 1
            errors.add(
                (way["id"], hit["tile"], hit["east_m"], hit["south_m"], hit["state"])
            )
    summary = {
        "assembly_sha256": manifest["assembly_sha256"],
        "totals": review["totals"],
        "findings_by_kind_and_status": {
            f"{kind}/{state}": n for (kind, state), n in sorted(counts.items())
        },
        "tiles_with_findings": len({e[1] for e in errors}),
        "seam_area_m2": verification["paved_surface_unmatched_seam_area_m2"],
        "terrain_seams": verification["shared_terrain_edges_checked"],
        "mesh_topology_defects": verification["meshes_with_topology_defects"],
        "physical_extents_m": verification["physical_extents_m"],
        "max_mesh_triangles": read("quality.json")["largest_mesh_triangles"],
    }
    source = (
        review["bounds_wsen"],
        review["source_responses_sha256"],
        review["max_sample_spacing_m"],
        review["burial_tolerance_m"],
        {w["id"]: (w["kind"], sum(w["samples"].values())) for w in review["ways"]},
    )
    return summary, errors, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base, old, s = snapshot(args.baseline)
    candidate, new, t = snapshot(args.candidate)
    if s != t:
        raise ValueError("Route source, sample coverage or sampling protocol differs")
    report = {
        "baseline": base,
        "candidate": candidate,
        "map_responses_sha256": s[1],
        "sample_spacing_m": s[2],
        "burial_tolerance_m": s[3],
        "location_findings": {
            "resolved": len(old - new),
            "added": len(new - old),
            "persistent": len(old & new),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report["location_findings"]))
