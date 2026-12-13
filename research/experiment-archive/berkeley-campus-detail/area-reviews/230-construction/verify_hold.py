"""Verify V21 packed route evidence and emit the scoped hold receipt."""
import json

from merge_checked_native import field, open_mapping
from probe import EXPECTED, OUT, PLACE, V21, WAYS, digest, read

observation = read(OUT / "observation.json")
audit_path = V21 / "V21 Route centerline audit.json"
audit = read(audit_path)
assert digest(PLACE) == audit["packed_place_sha256"] == observation["baseline_sha256"] == EXPECTED
ledger = {row["way"]: row for row in audit["routes"]}
with open_mapping(PLACE) as packed:
    _, _, manifest = field(packed, "manifest")

results = {}
for way in WAYS:
    rows = [row for row in observation["centerline"] if way in row["way"]]
    gaps = []
    for row in rows:
        levels = {category: max(hit["elevation_m"] for hit in row["packed_hits"]
                               if hit["category"] == category)
                  for category in ("terrain", "route")}
        gaps.append(round(levels["terrain"] - levels["route"], 6))
    buried = sum(gap > .02 for gap in gaps)
    assert (len(rows), buried) == (ledger[way]["positions"], ledger[way]["buried_over_2cm"])
    results[way] = {"positions": len(rows), "buried_over_2cm": buried,
                    "max_burial_m": max(gaps), "terrain_minus_route_m": gaps}

def samples(file, positions):
    rows = {tuple(xy): (levels, returns) for xy, levels, returns in read(OUT / file)}
    selected = []
    for xy in positions:
        levels, returns = rows[xy]
        assert all(row[0] > 0 for row in returns)
        selected.append({"east_south_m": xy, "packed_m": levels,
                         "class_2_count_min_median_max": dict(zip(("2021", "2018"), returns, strict=True))})
    return selected

receipt = {
    "status": "candidate_hold",
    "owner_tile": "r03_c07",
    "feature_ids": list(WAYS),
    "baseline": str(PLACE),
    "baseline_sha256": EXPECTED,
    "centerline": results,
    "paired_samples": {
        "w314733753_lower_sub_run": samples("paired-stations.json",
                                            [(1075.5, 527), (1076, 526.5), (1076.5, 527), (1077, 526.5)]),
        "w1341433073_upper_junction": samples("paired-eastern-stations.json",
                                              [(1094.5, 543.5), (1095, 544), (1095, 544.5),
                                               (1095, 545), (1095, 545.5)]),
    },
    "hold_reasons": {
        "w314733753": "Paired lower sub-run returns identify a low strip, but the first riser and lateral edges are unresolved. The courtyard ground photo shows partial steps without a registered match to the low strip. At (1077, 526.5) both flights fall below the packed tread by 0.23–0.27 m, so simply exposing all existing treads would retain an unsupported rise.",
        "w1341433073": "At the upper junction with w911879073 and Wurster Courtyard the paired elevations favor existing concrete at four eastern sample points, but the adjoining northern point differs by 0.36–0.42 m. The buried bends lack paired low returns, and the photographed Haas stairs and ramp are a separate location. No supported landing perimeter or tie-in was found.",
    },
    "packed_readback": {"mesh_chunks": len(manifest["meshes"]), "changed_nodes": [],
                        "changed_placements": [], "candidate_exported": False},
    "sources": {
        "manifest": str(V21 / "Rebuilt/geometry/manifest.json"),
        "audit": str(audit_path),
        "pinned_surveys": observation["survey"],
        "raw_crops": {p.name: digest(p) for p in sorted(OUT.glob("*.npz"))},
        "photos": {str(p.relative_to(OUT.parent.parent)): digest(p) for p in [
            OUT.parent / "70/haas-entrance.jpg",
            OUT.parent / "70/haas-ramp.jpg",
            OUT.parent.parent / "accessibility-photos/ce2496acca46b41d74.jpg",
            OUT.parent / "57/plan/ced-2025-west.jpg",
        ]},
    },
    "limitations": ["0.5 m square windows in the build frame; only class 2 is used in comparisons.",
                    "No native candidate, merge spec, Studio session or publication."],
}
(OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(EXPECTED, len(manifest["meshes"]), results)
