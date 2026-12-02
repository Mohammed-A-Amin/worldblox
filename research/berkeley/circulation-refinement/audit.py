"""Ray-test assembled geometry at fresh stations across mapped route widths."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
import trimesh
from assemble import file_hash

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)


def side_probes(ways, tile, grid):
    groups = defaultdict(list)
    for f in ways:
        if f.kind not in {"road", "bridge", "steps"}:
            continue
        offset = min(1.0, 0.25 * f.geometry.area / f.centerline.length)
        coords = np.asarray(f.centerline.coords)
        for start, delta in zip(coords, np.diff(coords, axis=0)):
            length = np.linalg.norm(delta)
            if length < 0.01:
                continue
            count = int(np.ceil(length / 2))
            center = start + (np.arange(count)[:, None] + 0.37) / count * delta
            normal = np.array([-delta[1], delta[0]]) / length * offset
            points = np.vstack((center + normal, center - normal))
            # Half-open tile ownership and clipping agree at the outer grid.
            allowed = np.all(points >= tile.bounds[:2], axis=-1) & np.all(
                points < tile.bounds[2:], axis=-1
            )
            points = points[allowed & shapely.intersects_xy(f.geometry, *points.T)]
            groups[f.material].extend((f, x, z) for x, z in points)
    return groups


def audit(build, assembly, tops):
    manifest = json.loads((build / "manifest.json").read_text())
    base = build / manifest["assembly"]
    if (build / "with-south-hall.json").exists():
        base = build / "with-south-hall.glb"
    receipt = json.loads(assembly.with_suffix(".json").read_text())
    if (
        file_hash(base) != receipt["source_sha256"]
        or file_hash(assembly) != receipt["assembly_sha256"]
    ):
        raise ValueError("Expected assets in assembly receipt differ")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    sources = json.loads((build / "sources.json").read_text())["map"][
        "responses_sha256"
    ]
    scenery = pinned_scenery(grid, Path(".cache"), sources)
    old, new = [trimesh.load(c, force="scene", process=False) for c in (base, assembly)]
    if set(old.graph.nodes_geometry) != set(new.graph.nodes_geometry):
        raise ValueError("Node inventory changed")
    for n in old.graph.nodes_geometry:
        ao, go = old.graph[n]
        an, gn = new.graph[n]
        if not np.array_equal(ao, an):
            raise ValueError("Object transform changed")
        if not n.endswith("_ground"):
            a, b = old.geometry[go], new.geometry[gn]
            if not np.array_equal(a.vertices, b.vertices) or not np.array_equal(
                a.faces, b.faces
            ):
                raise ValueError("A nonterrain object changed geometry")
    counts = defaultdict(lambda: defaultdict(Counter))
    max_delta = 0
    for tile in grid.tiles():
        near = scenery.index.query(tile.polygon, predicate="intersects")
        ways = [scenery.features[i] for i in near]
        all_groups = {
            "previous_centerline": samples_by_material(scenery, tile, grid),
            "fresh_offset_points": side_probes(ways, tile, grid),
        }
        materials = set.union(*(set(groups) for groups in all_groups.values()))
        geometries = surface_meshes(old, tile.key, materials)
        terrain = surface_meshes(new, tile.key, set())["ground"]
        diagnostic = trimesh.load(
            tops / (tile.key + "-clearance_guard.glb"), force="mesh", process=False
        )
        for protocol, groups in all_groups.items():
            for material, records in groups.items():
                if not records:
                    continue
                pos = np.array([r[1:] for r in records])
                local = pos - origin[[0, 2]]
                surfaces = surface_heights(geometries.get(material), local)
                y0, y1 = [
                    surface_heights(m, local) for m in (geometries["ground"], terrain)
                ]
                patch = surface_heights(diagnostic, pos) - origin[1]
                if not np.isfinite(np.column_stack([y0, y1, patch])).all():
                    raise ValueError("Terrain surface lost coverage")
                max_delta = max(max_delta, float(np.max(np.abs(patch - y1))))
                status = np.column_stack(
                    [
                        np.ones(len(pos), bool),
                        np.isfinite(surfaces),
                        surfaces - y0 < -0.02,
                        surfaces - y1 < -0.02,
                        (surfaces - y0 >= -0.02) & (surfaces - y1 < -0.02),
                        surfaces - y0 < -0.50,
                        surfaces - y1 < -0.50,
                        (surfaces - y0 >= -0.50) & (surfaces - y1 < -0.50),
                        (surfaces - y0 <= 0.30) & (surfaces - y1 > 0.30),
                        (surfaces - y0 <= 0.50) & (surfaces - y1 > 0.50),
                    ]
                )
                names = (
                    "sampled",
                    "expected_material_present",
                    "base_buried",
                    "candidate_buried",
                    "new_burial",
                    "base_buried_over_50cm",
                    "candidate_buried_over_50cm",
                    "new_burial_over_50cm",
                    "new_gap_over_30cm",
                    "new_gap_over_50cm",
                )
                kinds = np.array([r[0].kind for r in records])
                for kind in np.unique(kinds):
                    counts[protocol][kind].update(
                        dict(zip(names, status[kinds == kind].sum(axis=0)))
                    )
    if max_delta > 0.001:
        raise ValueError(
            f"Patch simplification changed a sampled height by {max_delta} m"
        )
    return {
        "source_sha256": receipt["source_sha256"],
        "assembly_sha256": receipt["assembly_sha256"],
        "unchanged_nonterrain_object_geometry": len(old.graph.nodes_geometry)
        - grid.rows * grid.cols,
        "maximum_compaction_and_glb_roundtrip_delta_on_probe_m": max_delta,
        "results": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("tops", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.build, args.assembly, args.tops))
