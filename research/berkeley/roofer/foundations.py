"""Audit existing and replaced shell bases against the same emitted terrain."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import trimesh

glb = import_module("research.berkeley.circulation-refinement.assemble")
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def stations(poly):
    inside = poly.buffer(-0.25)
    if inside.is_empty:
        return np.empty((0, 2))
    parts = getattr(inside, "geoms", (inside,))
    points = []
    for part in parts:
        for ring in (part.exterior, *part.interiors):
            n = int(np.ceil(ring.length))
            points.extend(
                ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)
            )
    return np.asarray(points).reshape(-1, 2)


def bottom(mesh, xy):
    mesh = mesh.copy()
    mesh.vertices[:, 1] *= -1
    mesh.faces = mesh.faces[:, ::-1]
    return -mesh_heights(mesh, xy)


def clearances(a, b):
    common = np.isfinite(a) & np.isfinite(b)
    av, bv = a[common], b[common]
    return {
        "stations": len(a),
        "common": int(common.sum()),
        "lost": int((np.isfinite(a) & ~np.isfinite(b)).sum()),
        "gained": int((np.isfinite(b) & ~np.isfinite(a)).sum()),
        "baseline_gap": int((av > 0.3).sum()),
        "native_gap": int((bv > 0.3).sum()),
        "new_gap": int(((bv > 0.3) & (av <= 0.3)).sum()),
        "resolved_gap": int(((av > 0.3) & (bv <= 0.3)).sum()),
        "max_baseline_clearance_m": float(av.max()) if len(av) else None,
        "max_native_clearance_m": float(bv.max()) if len(bv) else None,
    }


def assess(
    region, parent, candidate, manifest, cache, *, all_shells=False, parent_receipt=None
):
    info = json.loads((region / "manifest.json").read_bytes())
    record = json.loads(manifest.read_bytes())
    expected_parent = record["parent_sha256"]
    if parent_receipt:
        middle = json.loads(parent_receipt.read_bytes())
        if middle["assembly_sha256"] != expected_parent:
            raise ValueError("Assembly receipts do not join")
        expected_parent = middle["parent_sha256"]
    if expected_parent != glb.file_hash(parent) or record[
        "assembly_sha256"
    ] != glb.file_hash(candidate):
        raise ValueError("Wrong model pair")
    old, new = [
        trimesh.load(p, force="scene", process=False, skip_materials=True)
        for p in (parent, candidate)
    ]
    grid = Grid(info["bounds_wsen"], info["tile_size_m"])
    origin = np.array(info["assembled_origin_east_up_south_m"])
    feats, _, source = load_map(grid, cache / "osm")
    if (
        source["responses_sha256"]
        != json.loads((region / "sources.json").read_bytes())["map"]["responses_sha256"]
    ):
        raise ValueError("Footprint sources changed")
    polygons = {i: p.intersection(grid.polygon) for i, p, _ in feats}
    cases = []
    if all_shells:
        placement = json.loads((region / "with-south-hall.json").read_bytes())
        nodes = feature_nodes(old, info["features"], placement)
        for ident, names in sorted(nodes.items()):
            if ident == placement["feature_id"]:
                continue
            shells = [n for n in names if n.endswith("_building")]
            if not shells:
                raise ValueError(f"No shell for {ident}")
            cases.append((shells, ident, stations(polygons[ident])))
    else:
        for node, item in sorted(record["replaced_nodes"].items()):
            ident = item["id"]
            cases.append(([node], ident, stations(polygons[ident])))
    terrain_nodes = [
        name for name in old.graph.nodes_geometry if name.endswith("_ground")
    ]
    ground = _world_mesh(old, terrain_nodes, origin)
    values = mesh_heights(ground, np.concatenate([xy for _, _, xy in cases]))
    result = {}
    offset = 0
    for names, ident, xy in cases:
        terrain = values[offset : offset + len(xy)]
        offset += len(xy)
        a, b = [
            bottom(_world_mesh(scene, names, origin), xy) - terrain
            for scene in (old, new)
        ]
        result[ident] = {
            **({"node": names[0]} if len(names) == 1 else {"nodes": names}),
            **clearances(a, b),
        }
    exclude = [
        k for k, r in result.items() if r["lost"] or r["new_gap"] or not r["common"]
    ]
    totals = {
        k: sum(r[k] for r in result.values())
        for k in (
            "stations",
            "common",
            "lost",
            "gained",
            "baseline_gap",
            "native_gap",
            "new_gap",
            "resolved_gap",
        )
    }
    return {
        "parent_sha256": expected_parent,
        "assembly_sha256": record["assembly_sha256"],
        "features": result,
        "restore": exclude,
        "totals": totals,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("region", "parent", "candidate", "manifest", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--all-shells", action="store_true")
    p.add_argument("--parent-receipt", type=Path)
    a = p.parse_args()
    result = assess(
        a.region,
        a.parent,
        a.candidate,
        a.manifest,
        a.cache,
        all_shells=a.all_shells,
        parent_receipt=a.parent_receipt,
    )
    write_json(a.output, result)
    print(result["totals"], len(result["restore"]))
