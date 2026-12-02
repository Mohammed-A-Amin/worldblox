"""Prefer the fitted shell when two plausible roof models disagree substantially."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from research.berkeley.roofer.combine import copy_attribute, glb, signature
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.terrain_fit import raster_centers


def assess(base, native, poly):
    xy = raster_centers(poly.bounds, 1, (0.5, 0.5))
    xy = xy[shapely.contains_xy(poly.buffer(-0.25), *xy.T)]
    orig, other = [mesh_heights(m, xy) for m in (base, native)]
    common = np.isfinite(orig) & np.isfinite(other)
    lost = int((np.isfinite(orig) & ~np.isfinite(other)).sum())
    row = {"common": int(common.sum()), "lost": lost, "route": "retain_fused"}
    if lost or common.sum() < 20:
        return row
    delta = abs(orig[common] - other[common])
    p90 = float(np.quantile(delta, 0.9))
    peak = float(delta.max())
    return {
        **row,
        "p90_disagreement_m": p90,
        "max_disagreement_m": peak,
        "route": "retain_native" if p90 <= 0.5 and peak <= 1.5 else "retain_fused",
    }


def apply(args):
    args.output.mkdir(parents=True, exist_ok=False)
    combos = json.loads((args.combined / "assembly.json").read_bytes())
    native = json.loads((args.native / "assembly.json").read_bytes())
    info = json.loads((args.region / "manifest.json").read_bytes())
    if (
        native["assembly_sha256"] != combos["parent_sha256"]
        or glb.file_hash(args.combined / "campus.glb") != combos["assembly_sha256"]
        or glb.file_hash(args.fitted) != combos["fusion_sha256"]
    ):
        raise ValueError("Model versions disagree")
    grid = Grid(info["bounds_wsen"], info["tile_size_m"])
    origin = info["assembled_origin_east_up_south_m"]
    osm, _, source = load_map(grid, args.cache / "osm")
    if (
        source["responses_sha256"]
        != json.loads((args.region / "sources.json").read_bytes())["map"][
            "responses_sha256"
        ]
    ):
        raise ValueError("Wrong map")
    polys = {k: p.intersection(grid.polygon) for k, p, _ in osm}
    base = args.combined / "campus.glb"
    parent, data, old = signature(base)
    fitted, other, new = signature(args.fitted)
    origins = {n["name"]: n["mesh"] for n in fitted["nodes"]}
    siblings = {n["name"]: n["mesh"] for n in parent["nodes"]}
    a, b = [
        trimesh.load(p, force="scene", process=False, skip_materials=True)
        for p in (args.fitted, base)
    ]
    binary = bytearray(data)
    rows = {}
    touched = set()
    for node, r in native["replaced_nodes"].items():
        np.testing.assert_array_equal(old[node][1], new[node][1])
        ident = r["id"]
        decision = assess(
            _world_mesh(a, [node], origin), _world_mesh(b, [node], origin), polys[ident]
        )
        rows[ident] = {**decision, "node": node}
        if decision["route"] == "retain_native":
            continue
        donor = fitted["meshes"][origins[node]]["primitives"][0]
        receive = parent["meshes"][siblings[node]]["primitives"][0]
        if donor["attributes"].keys() != receive["attributes"].keys():
            raise ValueError("Mismatched ordinary shell attributes")
        for key, index in donor["attributes"].items():
            receive["attributes"][key] = copy_attribute(
                fitted, other, index, parent, binary
            )
        receive["indices"] = copy_attribute(
            fitted, other, donor["indices"], parent, binary
        )
        touched.add(node)
    parent["buffers"][0]["byteLength"] = len(binary)
    target = args.output / "campus.glb"
    target.write_bytes(glb.GLB_TOOLS["wire_glb"](parent, binary))
    _, _, after = signature(target)
    if set(after) != set(old):
        raise ValueError("Node inventory changed")
    for node, (digest, pose) in after.items():
        np.testing.assert_array_equal(old[node][1], pose)
        if digest != (new if node in touched else old)[node][0]:
            raise ValueError(f"Unexpected mesh attributes at {node}")
    write_json(
        args.output / "assembly.json",
        {
            "parent_sha256": combos["assembly_sha256"],
            "assembly_sha256": glb.file_hash(target),
            "decisions": rows,
            "restored_fitted": len(touched),
            "verified_unchanged_nodes": len(old) - len(touched),
        },
    )
    write_json(
        args.output / "scope.json",
        {"modified": sorted(touched), "removed": [], "added": [], "moved": []},
    )
    print("restored", len(touched), "native", len(rows) - len(touched))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("region", "native", "combined", "fitted", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    apply(p.parse_args())
