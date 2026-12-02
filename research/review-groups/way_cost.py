"""Count the local OSM-way edits required to match frozen circulation improvements."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)

# Reuse the exact off-center protocol and artifact readers of the original audit.
METHOD = Path(__file__).resolve().parents[1] / "berkeley" / "circulation-refinement"
sys.path.insert(0, str(METHOD))
from assemble import file_hash
from audit import side_probes


def clusters(rows):
    if not rows:
        return {}
    # Edges join two different OSM ways with at least one pair of nearby failing
    # probes. Distances are operational grouping choices, not physical diagnoses.
    ids = np.asarray([r[0] for r in rows])
    points = np.array([r[1] for r in rows])
    tree = cKDTree(points)
    counts = Counter(ids.tolist())
    ranked = sorted(counts.values(), reverse=True)
    output = {
        "ways": len(counts),
        "probes": len(rows),
        "top_three_ways_probes": sum(ranked[:3]),
        "ways_reaching_half_of_probes": int(
            np.searchsorted(np.cumsum(ranked), len(rows) / 2) + 1
        ),
    }
    for radius in (10, 20, 40):
        graph = nx.Graph()
        graph.add_nodes_from(counts)
        pairs = tree.query_pairs(radius, output_type="ndarray")
        graph.add_edges_from((ids[i], ids[j]) for i, j in pairs if ids[i] != ids[j])
        components = sorted(
            (sum(counts[k] for k in group), len(group))
            for group in nx.connected_components(graph)
        )
        output[f"within_{radius}m"] = {
            "groups": len(components),
            "largest_group_probes": components[-1][0],
            "largest_group_ways": components[-1][1],
            "top_three_groups_probes": sum(p for p, _ in components[-3:]),
        }
    return output


def summarize(rows):
    # Each input row records the same independent geometric measurement protocol
    # in two versions of the assembled campus, paired by kind, OSM ID and position.
    by_way = defaultdict(Counter)
    kinds = {}
    deep = []
    for fid, kind, pos, old, new in rows:
        kinds[fid] = kind
        counts = by_way[fid]
        counts["probes"] += 1
        for name, condition in (
            ("old_buried", old < -0.02),
            ("new_buried", new < -0.02),
            ("resolved", old < -0.02 and new >= -0.02),
            ("introduced", old >= -0.02 and new < -0.02),
            ("new_excess_gap", old <= 0.30 and new > 0.30),
            ("new_severe_gap", old <= 0.50 and new > 0.50),
            ("new_deep", old >= -0.50 and new < -0.50),
            ("deep_resolved", old < -0.5 and new >= -0.5),
        ):
            counts[name] += int(condition)
        if new < -0.5:
            deep.append((fid, pos))
    old_ids = {fid for fid, c in by_way.items() if c["old_buried"]}
    new_ids = {fid for fid, c in by_way.items() if c["new_buried"]}
    touched = {fid for fid, c in by_way.items() if c["resolved"]}
    totals = sum(by_way.values(), Counter())
    return {
        "distinct_ways_sampled": len(by_way),
        "probes": totals["probes"],
        "initially_buried_ways": len(old_ids),
        "still_buried_ways": len(new_ids),
        "fully_cleared_ways": len(old_ids - new_ids),
        "partly_improved_ways_with_remaining_burial": len(touched & new_ids),
        "minimum_distinct_local_way_targets_to_match_resolved_probes": len(touched),
        "way_targets_by_kind": dict(sorted(Counter(kinds[k] for k in touched).items())),
        "required_way_targets_per_100_all_sampled_ways": round(
            100 * len(touched) / len(by_way), 3
        )
        if by_way
        else None,
        "required_way_targets_per_100_initially_buried_ways": round(
            100 * len(touched) / len(old_ids), 3
        )
        if old_ids
        else None,
        "newly_buried_ways": len(new_ids - old_ids),
        "newly_buried_probes": totals["introduced"],
        "new_excess_gap_probes": totals["new_excess_gap"],
        "newly_buried_over_50cm_probes": totals["new_deep"],
        "new_clearance_over_50cm_probes": totals["new_severe_gap"],
        "resolved_burial_probes": totals["resolved"],
        "previous_buried_probes": totals["old_buried"],
        "remaining_buried_probes": totals["new_buried"],
        "remaining_deep_probe_clustering": clusters(deep),
        # A reproducible set fingerprint allows independent audits without disclosing
        # site IDs in proposal packets or conflating repeated probes with edits.
        "local_way_target_set_sha256": hashlib.sha256(
            json.dumps(sorted(touched), separators=(",", ":")).encode()
        ).hexdigest(),
    }


def analyze(build, candidate, audit):
    original = json.loads((build / "manifest.json").read_text())
    prior = build / original["assembly"]
    if (build / "with-south-hall.json").exists():
        prior = build / "with-south-hall.glb"
    recorded = json.loads(audit.read_text())
    pair = (
        (recorded["source_sha256"], recorded["assembly_sha256"])
        if "results" in recorded
        else (recorded["original"], recorded["candidate"])
    )
    if (file_hash(prior), file_hash(candidate)) != pair:
        raise ValueError("Input GLBs differ from paired clearance audit")
    grid = Grid(original["bounds_wsen"], original["tile_size_m"])
    origin = np.asarray(original["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load(path, force="scene", process=False) for path in (prior, candidate)
    ]
    sources = json.loads((build / "sources.json").read_text())["map"][
        "responses_sha256"
    ]
    scenery = pinned_scenery(grid, Path(".cache"), sources)
    samples = defaultdict(list)
    for tile in grid.tiles():
        near = scenery.index.query(tile.polygon, predicate="intersects")
        ways = [scenery.features[i] for i in near]
        protocols = {
            "previous_centerline": samples_by_material(scenery, tile, grid),
            "fresh_offset_points": side_probes(ways, tile, grid),
        }
        mats = set.union(*(set(p) for p in protocols.values()))
        base = surface_meshes(scenes[0], tile.key, mats)
        changed = surface_meshes(scenes[1], tile.key, mats)
        for mode, by_material in protocols.items():
            for material, entries in by_material.items():
                if not entries:
                    continue
                points = np.array([v[1:] for v in entries])
                local = points - origin[[0, 2]]
                top = surface_heights(base[material], local)
                y0 = surface_heights(base["ground"], local)
                new_top = surface_heights(changed[material], local)
                y1 = surface_heights(changed["ground"], local)
                if not np.isfinite(np.column_stack([top, new_top, y0, y1])).all():
                    raise ValueError("Unexpected missing terrain or route material")
                samples[mode].extend(
                    (w.id, w.kind, tuple(pt), a, b)
                    for (w, _, _), pt, a, b in zip(
                        entries, points, top - y0, new_top - y1
                    )
                )
    if "results" in recorded:
        expected = recorded["results"]
    else:
        expected = {
            "previous_centerline": {
                k: {
                    "sampled": v["samples"],
                    "base_buried": v["before_buried"],
                    "candidate_buried": v["after_buried"],
                    "candidate_buried_over_50cm": v["after_over_50cm_deep"],
                }
                for k, v in recorded["by_kind"].items()
            }
        }
        if recorded["source_sha256"] != sources:
            raise ValueError("Centerline comparison uses different map snapshots")
    for mode, groups in expected.items():
        items = samples[mode]
        for kind, counts in groups.items():
            subset = [r for r in items if r[1] == kind]
            if (
                len(subset),
                sum(r[3] < -0.02 for r in subset),
                sum(r[4] < -0.02 for r in subset),
                sum(r[4] < -0.50 for r in subset),
            ) != (
                counts["sampled"],
                counts["base_buried"],
                counts["candidate_buried"],
                counts["candidate_buried_over_50cm"],
            ):
                raise ValueError(
                    "Recomputed per-way samples disagree with previous audit"
                )
    # Pool stations but deduplicate the identical ID and XY when protocols coincide.
    combined = {}
    for mode in ("previous_centerline", "fresh_offset_points"):
        for row in samples[mode]:
            key = (row[0], *row[2])
            if key in combined and row[3:] != combined[key][3:]:
                raise ValueError(
                    "Shared physical probe has inconsistent paired heights"
                )
            combined[key] = row
    return {
        "original_sha256": pair[0],
        "candidate_sha256": pair[1],
        "matched_audit_sha256": file_hash(audit),
        "actual_feature_keyed_overrides_in_shared_correction": 0,
        "combined": summarize(combined.values()),
        "individual_protocols": {
            name: summarize(rows) for name, rows in samples.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compiled = args.root / "circulation-refinement"
    out = {
        "schema": 1,
        "counterfactual": "If a local edit may change only its named OSM way, every distinct way with at least one baseline burial resolved in the guarded scene requires at least one local target. This is a lower bound on edits under that model. No single-way repair workload was run.",
        "shared_rule_scope": "Primary pair compares the original unfitted mesh with the rigid-contact constrained global ground fit plus the local triangle clearance guard. A secondary pair isolates the corridor refinement on the unconstrained fitted ground. Prior landmark work and constructing/validating the shared rule are outside the zero site-specific override count.",
        "repeated_local_agent_revisions": "Unobserved for the local-edit counterfactual. The shared method had three documented class-wide design iterations in Berkeley and a frozen Oakland application.",
        "thresholds": {"burial_m": 0.02, "deep_burial_m": 0.5, "excess_gap_m": 0.30},
    }
    out["method_sources_sha256"] = {
        str(path.relative_to(METHOD.parents[1])): file_hash(path)
        for path in (
            METHOD / "evaluate.py",
            METHOD / "assemble.py",
            METHOD.parent / "constrained-ground-fit" / "fit.py",
        )
    }
    out["corridor_only_on_unconstrained_fit_berkeley"] = analyze(
        args.root / "berkeley-fitted-terrain",
        compiled / "fitted-campus.glb",
        METHOD / "assembly-audit.json",
    )
    out["corridor_only_on_unconstrained_fit_oakland"] = analyze(
        compiled / "oakland",
        compiled / "oakland-candidate.glb",
        METHOD / "oakland-audit.json",
    )
    rigid = args.root / "constrained-ground-fit"
    out["two_stage_original_to_final_berkeley"] = analyze(
        args.root / "berkeley-groundcover-canopy",
        rigid / "rigid-stage2" / "guarded-campus.glb",
        rigid / "rigid-final-walk.json",
    )
    transfer = compiled / "oakland-rigid-transfer"
    out["two_stage_original_to_final_oakland"] = analyze(
        transfer / "original",
        transfer / "guarded-campus.glb",
        transfer / "rigid-final-walk.json",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, out)
