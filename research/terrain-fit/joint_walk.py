"""Compare the final combined terrain candidate to the original campus at identical route probes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import trimesh

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)


def walk(build, original, candidate, cache):
    manifest = json.loads((build / "manifest.json").read_text())
    sources = json.loads((build / "sources.json").read_text())["map"][
        "responses_sha256"
    ]
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    scenery = pinned_scenery(grid, cache, sources)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])[[0, 2]]
    scenes = [
        trimesh.load(p, force="scene", process=False) for p in (original, candidate)
    ]
    digests = []
    for p in (original, candidate):
        with p.open("rb") as f:
            digests.append(hashlib.file_digest(f, "sha256").hexdigest())
    if set(scenes[0].graph.nodes_geometry) != set(scenes[1].graph.nodes_geometry):
        raise ValueError("Different node inventories")
    totals = defaultdict(Counter)
    affected = defaultdict(lambda: (set(), set()))
    for tile in grid.tiles():
        groups = samples_by_material(scenery, tile, grid)
        surfaces = [surface_meshes(scene, tile.key, set(groups)) for scene in scenes]
        for mat, records in groups.items():
            xy = np.array([[x, z] for _, x, z in records]) - origin
            before, after = [
                surface_heights(s.get(mat), xy) - surface_heights(s.get("ground"), xy)
                for s in surfaces
            ]
            for (way, _, _), old, new in zip(records, before, after, strict=True):
                bucket = totals[way.kind]
                bucket["samples"] += 1
                if not (np.isfinite(old) and np.isfinite(new)):
                    bucket["missing_paired"] += 1
                    continue
                for key, val in (
                    ("before_buried", old < -0.02),
                    ("after_buried", new < -0.02),
                    ("new_burial", old >= -0.02 and new < -0.02),
                    ("resolved_burial", old < -0.02 and new >= -0.02),
                    ("before_over_50cm_deep", old < -0.5),
                    ("after_over_50cm_deep", new < -0.5),
                    ("new_depth_over_50cm", old >= -0.5 and new < -0.5),
                    ("new_clearance_over_30cm", old <= 0.30 and new > 0.30),
                ):
                    bucket[key] += int(val)
                for j, e in enumerate((old, new)):
                    if e < -0.02:
                        affected[way.kind][j].add(way.id)
    return {
        "original": digests[0],
        "candidate": digests[1],
        "source_sha256": sources,
        "by_kind": totals,
        "affected_ways": {
            k: {
                "before": len(v[0]),
                "after": len(v[1]),
                "new": len(v[1] - v[0]),
                "resolved": len(v[0] - v[1]),
            }
            for k, v in affected.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original_build", type=Path)
    p.add_argument("original_assembly", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    a = p.parse_args()
    write_json(
        a.output, walk(a.original_build, a.original_assembly, a.candidate, a.cache)
    )
