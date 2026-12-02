"""Join each frozen construction-only station shortlist with the W01 independent support mask."""

import json
from hashlib import sha256
import numpy as np

from shortlist import HERE, WALL, image_sources, plausible_pairs, Grid


def main():
    source = HERE / "source-shortlist.json"
    frozen = json.loads(source.read_bytes())
    stations = frozen["all_stations"]
    mask = json.loads((WALL / "plane-anchors.geojson").read_bytes())["features"]
    keys = {w["id"] for w in mask}
    comp = [q for q in stations if q["wall"] in keys]
    pri = json.loads((WALL / "primary_lidar-planes.json").read_bytes())["results"]
    cams, _ = image_sources(Grid())
    idx = {q["id"]: i for i, q in enumerate(cams)}
    xy = np.array([q["xy"] for q in cams])
    opts = []
    for s in comp:
        cc = bool(s["qualified_commons_pairs"])
        if not cc and not s["qualified_karta_pairs"]:
            continue
        ids = s["direct_commons_ids"] if cc else s["kartaview_ids"]
        count = s["qualified_commons_pairs"] if cc else s["qualified_karta_pairs"]
        rank = (
            -int(cc),
            -min(len(ids), 4),
            -min(count, 6),
            -pri[s["wall"]]["support_cells"],
            s["wall"],
            s["fraction"],
        )
        opts.append((rank, s, ids))
    rank, s, ids = min(opts, key=lambda v: v[0])
    ray = np.array(s["target_xy"]) - xy
    dist = np.linalg.norm(ray, axis=1)
    direction = ray / np.maximum(dist[:, None], 0.001)
    pairs = plausible_pairs([idx[k] for k in ids], cams, direction, dist)
    ordered = []
    for _, _, i, j, _, _ in pairs:
        for a in (i, j):
            if a not in ordered:
                ordered.append(a)
    stats = {}
    for group, values in (("all_primary", stations), ("crossflight_set", comp)):
        stats[group] = {}
        for prop in (
            "direct_commons_ids",
            "qualified_commons_pairs",
            "kartaview_ids",
            "qualified_karta_pairs",
        ):
            have = [q for q in values if q[prop]]
            stats[group][prop] = {
                "stations": len(have),
                "walls": len({r["wall"] for r in have}),
                "parents": len({r["parent"] for r in have}),
            }
    out = {
        "source_shortlist_sha256": sha256(source.read_bytes()).hexdigest(),
        "heldout_role": "This post-selection availability table restricts an already frozen construction-only candidate list to W01 cross-flight-localized axes. The primary-only global winner Sproul is also retained. The mask neither selects any camera nor refits a model.",
        "summary": stats,
        "target": s,
        "rank": rank,
        "chosen": [{**cams[i], "range_m": float(dist[i])} for i in ordered[:4]],
        "pairs": [
            {
                "photo_ids": [cams[i]["id"], cams[j]["id"]],
                "baseline_m": d,
                "ray_parallax_deg": angle,
            }
            for _, _, i, j, d, angle in pairs
        ],
    }
    (HERE / "anchored-shortlist.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n"
    )
    print(
        s["wall"],
        [
            (r["id"], r["sequence"], round(r["range_m"]), r["gps_accuracy_m"])
            for r in out["chosen"]
        ],
        out["pairs"][0],
        flush=True,
    )


if __name__ == "__main__":
    main()
