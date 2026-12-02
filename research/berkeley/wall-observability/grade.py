"""Evaluate airborne window-height plane support in matched physical 3D space across two dates."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
from shapely.strtree import STRtree
from extract import HERE, OUT, BUILDS, Grid
from planes import LABELS


def stats(vals):
    a = np.asarray(vals, dtype=float)
    if not a.size:
        return {"n": 0}
    return {
        "n": len(a),
        "median_m": float(np.median(a)),
        "mean_m": float(a.mean()),
        "p90_m": float(np.quantile(a, 0.9)),
    }


def position(p, s):
    return p["slope"] * (np.asarray(s) - p["mid_m"]) + p["offset_m"]


def isfit(row):
    return row["status"] == "measured"


def truth_points(lo, hi):
    return np.array([0.75 * lo + 0.25 * hi, 0.25 * lo + 0.75 * hi])


def pair_rows(con, ref):
    if not isfit(ref):
        return {"status": "no_independent_plane"}
    loc = truth_points(*ref["along_support_m"])
    truth = position(ref, loc)
    mapped = float(np.abs(truth).mean())
    row = {
        "mapped_vs_independent_mean_endpoint_error_m": mapped,
        "source_or_mapped_fallback_vs_independent_mean_endpoint_error_m": float(
            np.abs((position(con, loc) if isfit(con) else 0) - truth).mean()
        ),
    }
    if not isfit(con):
        return {**row, "status": "no_primary_plane"}
    lo = max(con["along_support_m"][0], ref["along_support_m"][0])
    hi = min(con["along_support_m"][1], ref["along_support_m"][1])
    h0 = max(con["height_support_m"][0], ref["height_support_m"][0])
    h1 = min(con["height_support_m"][1], ref["height_support_m"][1])
    group = lambda p: {tuple(v) for v in p["occupied_1m_along_absolute_navd88"]}
    shared = group(con) & group(ref)
    row.update(
        shared_along_extent_m=[lo, hi],
        shared_hag_extent_m=[h0, h1],
        common_absolute_along_navd88_cells=len(shared),
        common_1m_along_bins=len({x for x, z in shared}),
    )
    if hi - lo < 4 or h1 - h0 < 1 or not shared:
        return {**row, "status": "different_or_insufficient_sampled_patch"}
    probe = truth_points(lo, hi)
    c = position(con, probe)
    r = position(ref, probe)
    diff = np.abs(c - r)
    row.update(
        common_central_probe_along_m=probe.tolist(),
        common_primary_signed_positions_m=c.tolist(),
        common_independent_signed_positions_m=r.tolist(),
        common_mapped_error_mean_m=float(np.abs(r).mean()),
        common_primary_error_mean_m=float(diff.mean()),
        common_primary_error_max_m=float(diff.max()),
    )
    return {
        **row,
        "status": "dual_confirmed"
        if diff.max() <= 0.35
        else "interflight_disagreement",
    }


def lines(e):
    a = np.array(e["start"])
    b = a + e["length_m"] * np.array(e["axis"])
    return LineString([a, b])


def original_overlap(edges):
    previous = json.loads(Path("build/eave-edges/berkeley/edges.json").read_bytes())[
        "features"
    ]
    ids = list(edges)
    geom = [lines(edges[k]) for k in ids]
    tree = STRtree(geom)
    links = {}
    for old, r in previous.items():
        li = lines(r)
        candidates = []
        for j in tree.query(li, predicate="dwithin", distance=0.35):
            key = ids[j]
            e = edges[key]
            l = geom[j]
            if e["parent"] != r["parent"] or abs(np.dot(e["axis"], r["axis"])) < np.cos(
                np.deg2rad(5)
            ):
                continue
            common = l.intersection(li.buffer(0.35, cap_style="flat")).length
            if common >= 0.75 * min(l.length, li.length):
                candidates.append(key)
        links[old] = candidates
    return {
        "historical_selected": len(previous),
        "historical_linked_to_new_run": sum(bool(v) for v in links.values()),
        "current_runs_matching_historical": len({k for v in links.values() for k in v}),
        "matching_rule": "Same mapped parent, <=5-degree axial difference and at least 75% of shorter boundary within 0.35 m.",
    }


def summarize(ids, edges, fits, paired):
    summary = {
        "edges": len(ids),
        "parents": len({edges[k]["parent"] for k in ids}),
        "selected_length_m": sum(edges[k]["length_m"] for k in ids),
    }
    for lab, records in fits.items():
        vals = [records[k] for k in ids]
        accepted = [k for k in ids if isfit(records[k])]
        summary[lab] = {
            "raw_edge_assignments": sum(r["raw_points"] for r in vals),
            "edges_with_raw": sum(r["raw_points"] > 0 for r in vals),
            "edges_with_ground_and_roof": sum(
                r.get("usable_ground_top_stations", 0) > 0 for r in vals
            ),
            "window_height_raw_assignments": sum(
                r.get("window_band_returns", 0) for r in vals
            ),
            "edges_with_window_band_sample": sum(
                r.get("window_band_returns", 0) > 0 for r in vals
            ),
            "accepted_edges": len(accepted),
            "accepted_parents": len({edges[k]["parent"] for k in accepted}),
            "accepted_fraction_of_eligible_edges": len(accepted) / len(ids),
            "supported_along_range_sum_m": sum(
                records[k]["along_support_m"][1] - records[k]["along_support_m"][0]
                for k in accepted
            ),
            "support_spans_are": "Envelopes between outermost inliers; occluded gaps can remain inside them.",
            "outcomes": dict(Counter(r["status"] for r in vals)),
            "internal_normal_p90_m_distribution": stats(
                [records[k]["normal_p90_m"] for k in accepted]
            ),
        }
    scored = [paired[k] for k in ids if isfit(fits[LABELS[1]][k])]
    common = [r for r in scored if "common_primary_error_mean_m" in r]
    both = [k for k in ids if isfit(fits[LABELS[0]][k]) and isfit(fits[LABELS[1]][k])]
    yes = [k for k in ids if paired[k]["status"] == "dual_confirmed"]
    summary["cross_flight"] = {
        "outcomes": dict(Counter(paired[k]["status"] for k in ids)),
        "both_fitted_edges": len(both),
        "comparable_same_patch_edges": len(common),
        "confirmed_edges": len(yes),
        "confirmed_parents": len({edges[k]["parent"] for k in yes}),
        "confirmed_ids": yes,
        "confirmed_groundplan_edges_total_length_m": sum(
            edges[k]["length_m"] for k in yes
        ),
        "confirmed_sampled_along_range_sum_m": sum(
            np.ptp(paired[k]["shared_along_extent_m"]) for k in yes
        ),
        "confirmed_1m_along_bins_sum": sum(
            paired[k]["common_1m_along_bins"] for k in yes
        ),
        "confirmed_distinct_1m_cells_sum": sum(
            paired[k]["common_absolute_along_navd88_cells"] for k in yes
        ),
        "mapped_vs_all_independent_edges": stats(
            [r["mapped_vs_independent_mean_endpoint_error_m"] for r in scored]
        ),
        "primary_with_zero_fallback_vs_all_independent_edges": stats(
            [
                r["source_or_mapped_fallback_vs_independent_mean_endpoint_error_m"]
                for r in scored
            ]
        ),
        "mapped_vs_comparable_same_patch": stats(
            [r["common_mapped_error_mean_m"] for r in common]
        ),
        "primary_vs_comparable_same_patch": stats(
            [r["common_primary_error_mean_m"] for r in common]
        ),
    }
    return summary


def anchors(edges, fits, grades):
    grid = Grid()
    manifest = json.loads((Path(BUILDS["berkeley"]) / "manifest.json").read_bytes())
    names = {r["id"]: r.get("name") for r in manifest["features"]}
    items = []
    for k, cross in grades.items():
        if cross["status"] != "dual_confirmed":
            continue
        edge = edges[k]
        plane = fits[k]
        along = np.array(cross["shared_along_extent_m"])
        xy = (
            np.array(edge["start"])
            + along[:, None] * edge["axis"]
            + position(plane, along)[:, None] * edge["outward"]
        )
        lonlat = np.column_stack(grid.lonlat(*xy.T)).tolist()
        items.append(
            {
                "type": "Feature",
                "id": k,
                "geometry": {"type": "LineString", "coordinates": lonlat},
                "properties": {
                    "parent": edge["parent"],
                    "member_names": sorted(
                        {names[i] for i in edge["members"] if names.get(i)}
                    ),
                    "common_hag_m": cross["shared_hag_extent_m"],
                    "common_1m_along_navd88_cells": cross[
                        "common_absolute_along_navd88_cells"
                    ],
                    "mean_two_flight_normal_difference_m": cross[
                        "common_primary_error_mean_m"
                    ],
                    "mean_mapped_line_normal_difference_m": cross[
                        "common_mapped_error_mean_m"
                    ],
                },
            }
        )
    (HERE / "plane-anchors.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "description": "Primary flight upright-plane axis projected on WGS84 over each independently overlapping window-height support range. Intervening gaps can be occluded. These lines identify possible physical references for subsequent camera registration; they contain no measured opening geometry.",
                "features": items,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


def main():
    meta = json.loads((OUT / "edges.json").read_bytes())
    edges = meta["features"]
    fits = {
        lab: json.loads((HERE / (lab + "-planes.json")).read_bytes())["results"]
        for lab in LABELS
    }
    for r in fits.values():
        assert r.keys() == edges.keys()
    p = {k: pair_rows(fits[LABELS[0]][k], fits[LABELS[1]][k]) for k in edges}
    anchors(edges, fits[LABELS[0]], p)
    metadata = [{"id": k, **edges[k], **p[k]} for k in edges]
    (HERE / "cross-flight.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n"
    )
    reg = {
        family: summarize(
            [k for k, e in edges.items() if e["family"] == family], edges, fits, p
        )
        for family in ("ordinary", "landmark")
    }
    counts = meta["selection"]["counts"]
    lengths = meta["selection"]["lengths_m"]
    c = reg["ordinary"]["cross_flight"]
    coverage = {
        "mapped_ordinary_parent_envelopes": counts["ordinary_parents"],
        "all_exposed_ordinary_runs": counts["ordinary_all_exposed_runs"],
        "all_exposed_ordinary_length_m": lengths["ordinary_all_exposed_runs"],
        "qualifying_ordinary_runs": reg["ordinary"]["edges"],
        "dual_confirmed_share_all_mapped_runs": c["confirmed_edges"]
        / counts["ordinary_all_exposed_runs"],
        "dual_confirmed_share_eligible_runs": c["confirmed_edges"]
        / reg["ordinary"]["edges"],
        "ordinary_parents_with_a_confirmed_patch_fraction": c["confirmed_parents"]
        / counts["ordinary_parents"],
    }
    out = {
        "region": "Full Berkeley grid; 400 emitted mapped features, dissolved per OSM parent. Ordinary and hand-studied landmark cohorts are separate.",
        "coverage": coverage,
        "source_flights": meta["flights"],
        "map": meta["map"],
        "by_family": reg,
        "G01_selection_overlap": original_overlap(edges),
        "bound": "Each accepted record is an aligned upright scattering surface at 1.5–8.5m AGL, in a narrow strip around a mapped envelope. First/only returns, neighboring geometry, vegetation and changes between years remain possible. No window instances, sill corners, facade glass offsets, or co-registered facade cameras are measured. An eligible plane can support image registration in its directly sampled span only. 2018 is coarser and independent in acquisition, not ground truth for every material. Unmeasurable, short and contested edges keep the map prior. No historical 3D geometry was used.",
    }
    (HERE / "coverage.json").write_text(
        json.dumps(out, sort_keys=True, indent=1) + "\n"
    )
    for name, r in reg.items():
        print(
            name,
            r["edges"],
            [(lab, r[lab]["accepted_edges"]) for lab in LABELS],
            r["cross_flight"]["both_fitted_edges"],
            r["cross_flight"]["comparable_same_patch_edges"],
            r["cross_flight"]["confirmed_edges"],
        )


if __name__ == "__main__":
    main()
