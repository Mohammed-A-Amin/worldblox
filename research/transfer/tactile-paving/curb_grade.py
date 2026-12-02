"""Compare actual paved coverage behind connected curb nodes in two regional GLB exports."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from trial import Grid, approaches, compiled_paving, mesh_heights


def grade(before, after):
    meta, new = [json.loads((p / "manifest.json").read_bytes()) for p in (before, after)]
    if meta["bounds_wsen"] != new["bounds_wsen"] or meta["tile_size_m"] != new["tile_size_m"]:
        raise ValueError("Mismatched selections")
    grid = Grid(meta["bounds_wsen"], meta["tile_size_m"])
    sites = approaches(before, grid)
    if sites.keys() != approaches(after, grid).keys():
        raise ValueError("Changed mapped curb population")
    records = []
    uv = np.array([(u, v) for u in np.linspace(-.6, .6, 21) for v in np.linspace(.01, .61, 11)])
    for tile in meta["tiles"]:
        w, n, e, s = tile["bounds_east_south_m"]
        group = [(key, anchor, direction) for key, (anchor, direction) in sites.items()
                 if w+1 < anchor[0] < e-1 and n+1 < anchor[1] < s-1]
        if not group:
            continue
        xy = np.vstack([anchor - [w, n] + np.outer(uv[:, 0], [-d[1], d[0]]) + np.outer(uv[:, 1], d)
                        for _, anchor, d in group])
        hits = []
        for folder in (before, after):
            pavement = compiled_paving(trimesh.load(folder / tile["glb"], process=False))
            hits.append(mesh_heights(pavement, xy).reshape(len(group), -1))
        for (key, _, _), a, b in zip(group, *hits):
            paired = np.isfinite(a + b)
            records.append(dict(node=key, tile=tile["id"], before=int(np.isfinite(a).sum()),
                                after=int(np.isfinite(b).sum()),
                                lost=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                                max_paired_height_change_m=float(abs(a[paired]-b[paired]).max()) if paired.any() else None))
    return dict(before=meta['assembly_sha256'], after=new['assembly_sha256'], mapped=len(sites),
                interior_sites=len(records), probes_per_site=len(uv), rows=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    result = grade(args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
